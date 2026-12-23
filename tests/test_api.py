"""Phase (e): API e2e in dev-inprocess mode — create run, stream WebSocket to
completion, verify persisted state. Zero Redis, zero Docker, zero LLM calls."""
import importlib
import json

import pytest
from fastapi.testclient import TestClient

from analyst.eval.data_gen import generate

PLAN = """{"tasks": [
  {"id": "t1", "goal": "count work orders", "depends_on": [], "kind": "python"}
]}"""
CODE = ('```python\nimport os, json\nimport pandas as pd\n'
        'df = pd.read_csv(os.path.join(os.environ["DATA_DIR"], "work_orders.csv"))\n'
        'json.dump({"answer": f"There are {len(df)} work orders.", '
        '"data": {"n": len(df)}}, open("result.json", "w"))\n```')
APPROVE = '{"verdict": "approve", "reason": "fine"}'
V_PASS = '{"claims": [{"task_id": "t1", "claim": "count computed", "verdict": "pass", "note": ""}]}'
COUNCIL_SUPPORT = json.dumps({
    "verdict": "support", "conclusion": "There are 3000 work orders.",
    "answer_key": "3000_work_orders", "evidence_refs": ["t1"], "risks": [],
    "confidence": 0.9, "recommended_action": "accept",
    "target_task_id": None, "instruction": "",
})


@pytest.fixture()
def client(tmp_path, monkeypatch):
    data_dir = tmp_path / "sample"
    generate(data_dir, seed=7)

    script = {"planner": [{"text": PLAN}], "executor": [{"text": CODE}],
              "critic": [{"text": APPROVE}],
              "council_metric": [{"text": COUNCIL_SUPPORT}],
              "council_statistical": [{"text": COUNCIL_SUPPORT}],
              "council_data_quality": [{"text": COUNCIL_SUPPORT}],
              "validator": [{"text": V_PASS}]}
    script_file = tmp_path / "script.json"
    script_file.write_text(json.dumps(script))

    monkeypatch.setenv("ANALYST_DEV_INPROCESS", "1")
    monkeypatch.setenv("ANALYST_LLM_PROVIDER", "replay")
    monkeypatch.setenv("ANALYST_CASSETTE_SCRIPT", str(script_file))
    monkeypatch.setenv("ANALYST_SANDBOX", "subprocess")
    monkeypatch.setenv("ANALYST_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("ANALYST_MEMORY_DIR", str(tmp_path / "memory"))
    monkeypatch.setenv("ANALYST_UPLOAD_DIR", str(tmp_path / "uploads"))

    import analyst.api.app as app_module
    importlib.reload(app_module)  # rebuild store/bus with the patched env
    return TestClient(app_module.app), str(data_dir)


def test_create_stream_and_persist(client):
    api, data_dir = client
    r = api.post("/runs", json={"question": "how many work orders?",
                                "data_dir": data_dir, "no_memory": True,
                                "no_critic": False,
                                "council_mode": "always"})
    assert r.status_code == 202
    run_id = r.json()["run_id"]

    # The story must arrive EITHER live (node_update/answer events) or via the
    # replay message (if the run finished before we connected) — the client
    # protocol treats both as equivalent, so the test does too.
    saw_tasks = saw_answer = False
    with api.websocket_connect(f"/runs/{run_id}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "replay":
                run = msg["run"]
                if run.get("dag"):
                    saw_tasks = True
                if run.get("answer"):
                    saw_answer = True
                    assert "3000 work orders" in run["answer"]
            if msg["type"] == "node_update" and msg["tasks"]:
                saw_tasks = True
            if msg["type"] == "answer":
                saw_answer = True
                assert "3000 work orders" in msg["answer"]
            if msg["type"] == "stream_end":
                break
    assert saw_tasks and saw_answer

    run = api.get(f"/runs/{run_id}").json()
    assert run["status"] == "done"
    assert "3000" in run["answer"]
    assert any(e["node"] == "critic" for e in run["events"])  # full audit persisted
    assert len(run["council_findings"]) == 3
    assert run["council_decisions"][-1]["status"] == "consensus"
    assert run["council_routing"]["mode"] == "always"
    assert run["council_routing"]["invoked"] is True
    assert run["statistical_evidence"] == []
    assert run["predictive_evidence"] == []
    assert run["data_quality_report"]["table_count"] == 7
    assert run["data_quality_report"]["total_rows"] > 0
    assert api.get("/runs").json()[0]["run_id"] == run_id

    report = api.get(f"/runs/{run_id}/report")
    assert report.status_code == 200
    assert "3000 work orders" in report.text
    assert "attachment" in report.headers["content-disposition"]
    assert report.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'none'" in report.headers["content-security-policy"]
    evidence = api.get(f"/runs/{run_id}/report?format=json").json()
    assert evidence["dataset"]["content_hash"] == run["dataset_provenance"]["content_hash"]
    assert len(evidence["dataset"]["tables"]) == 7
    assert len(evidence["council_findings"]) == 3
    assert "events" not in evidence and "options" not in evidence
    assert run["created_at"] <= run["started_at"] <= run["finished_at"]

    # Export describes the data used during execution, even if source files change.
    from pathlib import Path

    (Path(data_dir) / "work_orders.csv").write_text("changed,data\n1,2\n")
    assert api.get(f"/runs/{run_id}/report?format=json").json()["dataset"] == evidence["dataset"]


def test_late_joiner_gets_full_replay(client):
    api, data_dir = client
    r = api.post("/runs", json={"question": "how many work orders?",
                                "data_dir": data_dir, "no_memory": True,
                                "council_mode": "always"})
    run_id = r.json()["run_id"]

    # wait for completion via polling (as a reconnecting client would)
    import time
    for _ in range(100):
        if api.get(f"/runs/{run_id}").json()["status"] == "done":
            break
        time.sleep(0.1)

    with api.websocket_connect(f"/runs/{run_id}/stream") as ws:
        replay = ws.receive_json()
        assert replay["type"] == "replay"
        assert replay["run"]["status"] == "done"
        assert ws.receive_json()["type"] == "stream_end"


def test_evidence_backed_product_defaults():
    from analyst.api.app import CreateRun

    request = CreateRun(question="how many work orders?")
    assert request.no_critic is True
    assert request.no_validator is False
    assert request.council_mode == "off"


def _seed_followup_parent(data_dir):
    import analyst.api.app as app_module
    from analyst.data import build_manifest
    from analyst.reporting import dataset_provenance

    app_module.store.create("parent", "How many work orders?", data_dir, {
        "provider": "replay", "sandbox": "subprocess", "no_memory": True,
        "no_critic": False, "council_mode": "always", "timeout": 30,
    })
    app_module.store.update(
        "parent", status="done", answer="There are 4000 work orders (an old disputed count).",
        dataset_provenance=dataset_provenance(build_manifest(data_dir)),
        claims=[{"task_id": "old", "claim": "count", "verdict": "caveat",
                 "note": "The old count may be wrong; recompute it."}],
    )
    return app_module.store


def _await_run(api, run_id):
    import time

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        run = api.get(f"/runs/{run_id}").json()
        if run["status"] in {"done", "error"}:
            assert run["status"] == "done", run["answer"]
            return run
        time.sleep(0.02)
    pytest.fail("follow-up did not complete")


def test_followup_executes_new_evidence_and_propagates_context_to_reviewers(client, monkeypatch):
    api, data_dir = client
    store = _seed_followup_parent(data_dir)
    captured = []
    from analyst.llm.replay import ReplayClient

    class InspectingClient:
        def __init__(self):
            self.replay = ReplayClient.from_env()

        def complete(self, *, role, system, user):
            captured.append((role, user))
            return self.replay.complete(role=role, system=system, user=user)

    monkeypatch.setattr("analyst.api.runner.make_client", lambda **kw: InspectingClient())
    response = api.post("/runs/parent/followups", json={"question": "  Recompute that count  "})
    assert response.status_code == 202
    child_id = response.json()["run_id"]
    child = _await_run(api, child_id)

    assert child["parent_run_id"] == "parent"
    assert child["question"] == "Recompute that count"
    assert "3000 work orders" in child["answer"]
    assert "4000" in child["followup_context"]["turns"][-1]["answer"]
    assert child["options"]["council_mode"] == "always"
    assert child["options"]["timeout"] == 30
    assert child["options"]["sandbox"] == "subprocess"
    for role in ("planner", "critic", "validator", "council_metric", "council_statistical",
                 "council_data_quality"):
        prompt = next(prompt for actual_role, prompt in captured if actual_role == role)
        assert "Current follow-up question: Recompute that count" in prompt
        assert "old count may be wrong" in prompt
    assert store.read("parent")["answer"].startswith("There are 4000")
    report = api.get(f"/runs/{child_id}/report?format=json").json()
    assert report["parent_run_id"] == "parent"
    assert report["followup_context"]["turns"][-1]["run_id"] == "parent"

    grandchild = api.post(f"/runs/{child_id}/followups", json={"question": "Confirm that again"})
    assert grandchild.status_code == 202
    result = _await_run(api, grandchild.json()["run_id"])
    assert [turn["run_id"] for turn in result["followup_context"]["turns"]] == ["parent", child_id]


def test_followup_rejects_changed_data_before_creating_a_job(client, monkeypatch):
    from pathlib import Path

    api, data_dir = client
    store = _seed_followup_parent(data_dir)
    (Path(data_dir) / "work_orders.csv").write_text("changed,data\n1,2\n")
    monkeypatch.setattr("analyst.api.runner.make_client", lambda **kw: pytest.fail("LLM access"))
    response = api.post("/runs/parent/followups", json={"question": "and by shift?"})

    assert response.status_code == 409
    assert "dataset changed" in response.json()["detail"]
    assert len(store.list_runs()) == 1


def test_worker_rechecks_fingerprint_before_any_model_access(client, monkeypatch):
    from pathlib import Path

    from analyst.api.runner import execute_run
    from analyst.followups import build_context

    _, data_dir = client
    store = _seed_followup_parent(data_dir)
    context = build_context(store.read("parent"))
    options = {"expected_dataset_hash": context.dataset_hash, "followup_context": context.model_dump()}
    store.create("queued-child", "and by shift?", data_dir, options)
    (Path(data_dir) / "work_orders.csv").write_text("changed,data\n1,2\n")
    accessed = []
    monkeypatch.setattr("analyst.api.runner.make_client", lambda **kw: accessed.append(True))
    execute_run("queued-child", "and by shift?", data_dir, options, store, lambda event: None)

    assert accessed == []
    assert store.read("queued-child")["status"] == "error"
    assert "changed while this follow-up was queued" in store.read("queued-child")["answer"]


@pytest.mark.parametrize("change", ["running", "error", "missing_fingerprint"])
def test_followup_rejects_ineligible_parent(client, change):
    api, data_dir = client
    store = _seed_followup_parent(data_dir)
    store.update("parent", **({"dataset_provenance": None} if change == "missing_fingerprint"
                              else {"status": change}))
    response = api.post("/runs/parent/followups", json={"question": "and by shift?"})
    assert response.status_code == 409
    assert len(store.list_runs()) == 1


@pytest.mark.parametrize("payload", [{"question": " "}, {"question": "x" * 2001},
                                    {"question": "and by shift?", "provider": "hosted"}])
def test_followup_validates_input_and_disallows_execution_option_overrides(client, payload):
    api, _ = client
    assert api.post("/runs/parent/followups", json=payload).status_code == 422


def test_unknown_run_404(client):
    api, _ = client
    assert api.get("/runs/nope").status_code == 404
    assert api.get("/runs/nope/report").status_code == 404


@pytest.mark.parametrize("status", ["queued", "running", "error"])
def test_report_requires_a_completed_run(client, status):
    api, _ = client
    import analyst.api.app as app_module

    app_module.store.create("incomplete", "a question", "data/sample", {})
    app_module.store.update("incomplete", status=status)
    assert api.get("/runs/incomplete/report").status_code == 409
    assert api.get("/runs/incomplete/report?format=exe").status_code == 422


def test_browser_csv_upload_builds_dataset_manifest(client):
    api, _ = client
    response = api.post(
        "/datasets",
        json={
            "files": [
                {"name": "orders.csv", "content": "order_id,amount\n1,12.5\n2,8.0\n"},
                {"name": "customers.csv", "content": "customer_id,segment\n1,A\n"},
            ]
        },
    )

    assert response.status_code == 201
    payload = response.json()
    assert {table["name"] for table in payload["tables"]} == {"orders", "customers"}
    assert payload["content_hash"]
    assert payload["data_dir"].endswith(payload["dataset_id"])
    assert payload["data_quality_report"]["table_count"] == 2
    assert payload["data_quality_report"]["total_rows"] == 3
    assert "quality_score" in payload["data_quality_report"]


def test_browser_csv_upload_rejects_path_traversal(client):
    api, _ = client
    response = api.post(
        "/datasets",
        json={"files": [{"name": "../secret.csv", "content": "id\n1\n"}]},
    )

    assert response.status_code == 400
    assert "invalid CSV filename" in response.json()["detail"]


def _store():
    import analyst.api.app as app_module
    return app_module.store


def _messages(api, run_id):
    received = []
    with api.websocket_connect(f"/runs/{run_id}/stream") as ws:
        while not received or received[-1]["type"] != "stream_end":
            received.append(ws.receive_json())
    return received


def test_run_that_ends_while_a_client_connects_is_still_announced(client, monkeypatch):
    from contextlib import asynccontextmanager

    import analyst.api.app as app_module

    api, data_dir = client
    store = _store()
    store.create("racing", "q", data_dir, {})
    store.update("racing", status="running")
    listen = app_module.bus.listen

    @asynccontextmanager
    async def finishes_meanwhile(run_id):
        store.update(run_id, status="done", answer="finished in the gap")
        async with listen(run_id) as next_event:
            yield next_event

    monkeypatch.setattr(app_module.bus, "listen", finishes_meanwhile)
    replay, end = _messages(api, "racing")
    assert replay["run"]["answer"] == "finished in the gap"
    assert end["type"] == "stream_end"


def test_silent_stream_falls_back_to_the_store(client, monkeypatch):
    """A worker that dies, or a lost message, must not leave the client waiting."""
    import analyst.api.app as app_module

    api, data_dir = client
    store = _store()
    store.create("silent", "q", data_dir, {})
    store.update("silent", status="running")
    monkeypatch.setattr(app_module, "STREAM_CHECK_S", 0.05)
    received = []
    with api.websocket_connect("/runs/silent/stream") as ws:
        received.append(ws.receive_json())
        store.update("silent", status="error", answer="worker died")
        while received[-1]["type"] != "stream_end":
            received.append(ws.receive_json())
    assert [m["type"] for m in received] == ["replay", "replay", "stream_end"]
    assert received[1]["run"]["answer"] == "worker died"


def test_replayed_events_are_not_delivered_twice(client):
    import asyncio

    import analyst.api.app as app_module

    api, data_dir = client
    store = _store()
    store.create("overlap", "q", data_dir, {})
    store.update("overlap", status="running")
    old = {"ts": 1.0, "node": "memory", "hits": [("m1", 0.9)]}  # a tuple becomes a JSON list
    new = {"ts": 2.0, "node": "plan"}
    store.append_event("overlap", old)
    with api.websocket_connect("/runs/overlap/stream") as ws:
        assert len(ws.receive_json()["run"]["events"]) == 1
        for event in ({"type": "node_update", "tasks": [], "new_events": [old, new]},
                      {"type": "stream_end"}):
            ws.portal.call(app_module.bus.publish, "overlap", event)
        assert ws.receive_json()["new_events"] == [new]
        assert ws.receive_json()["type"] == "stream_end"
    assert asyncio.iscoroutinefunction(app_module.bus.publish)


def test_run_from_a_stopped_server_is_closed(client):
    import subprocess
    import sys

    api, data_dir = client
    finished = subprocess.Popen([sys.executable, "-c", ""])
    finished.wait()
    store = _store()
    store.create("orphan", "q", data_dir, {})
    store.update("orphan", status="running", owner_pid=finished.pid)

    assert api.get("/runs").json()[0]["status"] == "error"
    assert "server stopped" in api.get("/runs/orphan").json()["answer"]
    assert _messages(api, "orphan")[-1]["type"] == "stream_end"


class _ScriptedClient:
    """Replays the fixture's script, running a hook before each model call."""

    def __init__(self, hook):
        from analyst.llm.replay import ReplayClient

        self.replay, self.hook = ReplayClient.from_env(), hook

    def complete(self, *, role, system, user):
        self.hook(role)
        return self.replay.complete(role=role, system=system, user=user)


def _execute(run_id, data_dir, monkeypatch, hook):
    from analyst.api.runner import execute_run

    store, published = _store(), []
    monkeypatch.setattr("analyst.api.runner.make_client", lambda **kw: _ScriptedClient(hook))
    options = {"no_memory": True}
    store.create(run_id, "how many work orders?", data_dir, options)
    execute_run(run_id, "how many work orders?", data_dir, options, store, published.append)
    return store.read(run_id), published


def test_cancel_stops_before_the_next_model_call(client, monkeypatch):
    api, data_dir = client
    called = []

    def cancel_while_planning(role):
        called.append(role)
        if role == "planner":
            assert api.post("/runs/stopme/cancel").status_code == 202

    run, published = _execute("stopme", data_dir, monkeypatch, cancel_while_planning)
    assert called == ["planner"]
    assert run["status"] == "cancelled"
    assert run["usage"]["calls"] == 1
    assert [m["type"] for m in published[-3:]] == ["answer", "status", "stream_end"]
    assert api.post("/runs/stopme/cancel").status_code == 409
    assert api.post("/runs/nope/cancel").status_code == 404


def test_crash_keeps_the_finished_steps(client, monkeypatch):
    api, data_dir = client

    def fail_validation(role):
        if role == "validator":
            raise RuntimeError("provider went away")

    run, published = _execute("crash", data_dir, monkeypatch, fail_validation)
    assert run["status"] == "error"
    assert "provider went away" in run["answer"]
    assert "not validated" in run["answer"] and "3000 work orders" in run["answer"]
    assert run["dag"]["t1"]["status"] == "done"
    assert api.get("/runs/crash/report").status_code == 409  # still not a finished analysis
    assert next(m for m in published if m["type"] == "answer")["answer"] == run["answer"]


def test_unreachable_queue_fails_the_request_and_the_run(client, monkeypatch):
    api, data_dir = client

    async def refuse(*args, **kwargs):
        raise ConnectionRefusedError("no redis")

    monkeypatch.delenv("ANALYST_DEV_INPROCESS")
    monkeypatch.setattr("arq.create_pool", refuse)
    response = api.post("/runs", json={"question": "q", "data_dir": data_dir})
    assert response.status_code == 503
    assert "Redis" in response.json()["detail"]
    assert api.get("/runs").json()[0]["status"] == "error"


@pytest.mark.parametrize("payload", [{"question": "  "}, {"question": "q", "timeout": 0}])
def test_unusable_run_requests_are_rejected(client, payload):
    api, _ = client
    assert api.post("/runs", json=payload).status_code == 422
    assert api.get("/runs").json() == []


def test_run_files_are_replaced_whole_and_foreign_files_ignored(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from analyst.api.runstore import RunStore

    store = RunStore(tmp_path)
    store.create("r1", "q", "d", {})
    (tmp_path / "last_run.json").write_text('{"question": "from the CLI"}')
    reader = RunStore(tmp_path)  # another process: does not share the writer's lock

    def write():
        for index in range(150):
            store.append_event("r1", {"index": index})

    with ThreadPoolExecutor(1) as pool:
        writing = pool.submit(write)
        while not writing.done():
            assert [run["run_id"] for run in reader.list_runs()] == ["r1"]
        writing.result()
    assert len(store.read("r1")["events"]) == 150
    assert not list(tmp_path.glob(".*"))


def test_redis_listener_is_subscribed_before_history_is_read():
    import asyncio

    from analyst.api.events import RedisEventBus

    log = []

    class PubSub:
        messages = [{"type": "subscribe"}, None, {"data": '{"type": "status"}'}]

        async def subscribe(self, channel):
            log.append(channel)

        async def get_message(self, ignore_subscribe_messages=False, timeout=0):
            return self.messages.pop(0)

        async def unsubscribe(self, channel):
            log.append("unsubscribed")

        async def aclose(self):
            log.append("closed")

    class Redis:
        def pubsub(self):
            return PubSub()

    async def scenario():
        bus = RedisEventBus()
        bus.redis = Redis()
        async with bus.listen("r1") as next_event:
            assert log == ["analyst:run:r1"]
            return await next_event(0.1), await next_event(0.1)

    assert asyncio.run(scenario()) == (None, {"type": "status"})
    assert log[-2:] == ["unsubscribed", "closed"]


def test_worker_publishes_in_order_and_survives_a_lost_connection(monkeypatch):
    """Sends that overlap can deliver "stream_end" before the answer."""
    import asyncio

    import analyst.api.worker as worker

    sent = []

    class Bus:
        async def publish(self, run_id, event):
            if event["type"] == "lost":
                raise ConnectionError("redis went away")
            await asyncio.sleep(0.05 if event["type"] == "answer" else 0)
            sent.append(event["type"])

    def fake_execute(run_id, question, data_dir, options, store, publish):
        for kind in ("lost", "answer", "stream_end"):
            publish({"type": kind})

    monkeypatch.setattr(worker, "make_run_store", lambda: None)
    monkeypatch.setattr(worker, "execute_run", fake_execute)
    assert asyncio.run(worker.run_analysis({"bus": Bus()}, "r1", "q", "d", {})) == "r1"
    assert sent == ["answer", "stream_end"]


def test_usage_counts_model_calls_only():
    from analyst.usage import usage_summary

    usage = usage_summary([
        {"node": "plan", "model": "m", "input_tokens": 10, "output_tokens": 5},
        {"node": "execute", "model": "m", "tokens": 20},
        {"node": "execute", "model": "m", "tokens": 30},
        {"node": "execute", "status": "ok"},  # reused result: no model, no cost
        {"node": "schedule", "dispatch": ["t1"]},
    ])
    assert usage == {"calls": 3, "tokens": 65, "by_agent": {
        "plan": {"calls": 1, "tokens": 15}, "execute": {"calls": 2, "tokens": 50}}}
