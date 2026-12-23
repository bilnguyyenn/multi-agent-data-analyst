"""Failure paths of the control loop: a correction must reach the answer, and one bad
step must not cost the user the steps that worked."""
import json

import pytest

from analyst.agents.planner import MAX_TASKS, PlanError, make_plan
from analyst.data import build_manifest
from analyst.graph.control_loop import build_graph
from analyst.graph.state import Budgets, MemoryHit
from analyst.llm.replay import ReplayClient
from analyst.sandbox.runner import make_runner


def plan(*tasks):
    return {"text": json.dumps({"tasks": [
        {"id": tid, "goal": f"goal {tid}", "depends_on": deps, **extra}
        for tid, deps, extra in tasks
    ]})}


def writes(value):
    return {"text": f"```python\nimport json\njson.dump({value!r}, open('result.json', 'w'))\n```"}


def verdicts(**by_task):
    return {"text": json.dumps({"claims": [
        {"task_id": tid, "claim": f"claim {tid}", "verdict": v, "note": f"note {tid}"}
        for tid, v in by_task.items()
    ]})}


CRASH = {"text": "```python\nimport json\nraise ValueError('cannot compute')\n```"}
FROM_T1 = {"text": "```python\nimport json, os\n"
                   "v = json.load(open(os.path.join(os.environ['DEPS_DIR'], 't1.json')))['data']\n"
                   "json.dump({'answer': f'derived from {v}', 'data': v}, "
                   "open('result.json', 'w'))\n```"}
CHAIN = plan(("t1", [], {}), ("t2", ["t1"], {}))
ONE = plan(("t1", [], {}))


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    (folder / "t.csv").write_text("a,b\n1,2\n3,4\n")
    return build_manifest(folder)


@pytest.fixture()
def run(dataset, monkeypatch):
    monkeypatch.setenv("ANALYST_SANDBOX", "subprocess")
    sandbox = make_runner("subprocess")

    def invoke(script, budgets=None, **options):
        options = {"critic_enabled": False, "validator_enabled": True, **options}
        graph = build_graph(ReplayClient(None, script=script), sandbox, **options)
        return graph.invoke(
            {"run_id": "r", "question": "q", "dataset": dataset, "budgets": budgets or Budgets()},
            config={"recursion_limit": 60},
        )

    return invoke


def test_rejected_step_also_recomputes_the_steps_built_on_it(run):
    state = run({
        "planner": [CHAIN],
        "executor": [writes({"answer": "base", "data": 1}), FROM_T1,
                     writes({"answer": "base", "data": 999}), FROM_T1],
        "validator": [verdicts(t1="fail"), verdicts(t1="pass", t2="pass")],
    })
    assert state["artifacts"]["t2"].outcome.result["data"] == 999
    assert state["answer"].startswith("derived from 999")


def test_failed_correction_keeps_the_original_with_its_objection(run):
    state = run({
        "planner": [ONE],
        "executor": [writes({"answer": "first version", "data": 1}), CRASH, CRASH, CRASH],
        "validator": [verdicts(t1="fail"), verdicts(t1="caveat")],
    })
    assert state["dag"]["t1"].status == "done"
    assert state["answer"].startswith("first version")
    assert "asked for a recomputation (note t1), but it failed" in state["answer"]


def test_result_built_on_a_replaced_input_is_never_restored(run):
    """t2 is rejected, but so is its input: the old t2 is stale, not merely disputed."""
    state = run({
        "planner": [CHAIN],
        "executor": [writes({"answer": "base", "data": 1}), FROM_T1,
                     writes({"answer": "base", "data": 999}), CRASH, CRASH, CRASH],
        "validator": [verdicts(t1="fail", t2="fail"), verdicts(t1="pass")],
    })
    assert state["dag"]["t2"].status == "failed"
    assert "derived from 1" not in state["answer"]
    assert "Partial results" in state["answer"] and "999" in state["answer"]


def test_recomputation_gets_its_own_attempts(run):
    state = run({
        "planner": [ONE],
        "executor": [CRASH, CRASH, writes({"answer": "v1"}), CRASH, writes({"answer": "v2"})],
        "validator": [verdicts(t1="fail"), verdicts(t1="pass")],
    })
    assert state["answer"].startswith("v2")


def test_attempt_budget_from_the_run_is_respected(run):
    state = run({"planner": [ONE], "executor": [CRASH]}, budgets=Budgets(max_task_attempts=0))
    assert state["dag"]["t1"].status == "failed"


class Memory:
    def __init__(self, hits=(), broken=False):
        self.hits, self.broken = list(hits), broken

    def query(self, *args):
        if self.broken:
            raise RuntimeError("embedding model unavailable")
        return self.hits

    def store_run(self, **kwargs):
        if self.broken:
            raise RuntimeError("database locked")
        return 0


def test_rejected_memory_is_computed_fresh_not_reused_again(run):
    hit = MemoryHit(id="m1", goal="goal t1", result={"answer": "remembered"},
                    run_id="old", task_id="t1", similarity=0.9)
    state = run({
        "planner": [plan(("t1", [], {"kind": "reuse", "reuse_of": "m1"}))],
        "executor": [writes({"answer": "fresh"})],
        "validator": [verdicts(t1="fail"), verdicts(t1="pass")],
    }, memory=Memory([hit]))
    assert state["answer"].startswith("fresh")
    assert state["dag"]["t1"].kind == "python"


def test_broken_memory_does_not_cost_the_answer(run):
    state = run({"planner": [ONE], "executor": [writes({"answer": "computed"})],
                 "validator": [verdicts(t1="pass")]}, memory=Memory(broken=True))
    assert state["answer"].startswith("computed")
    errors = [e["error"] for e in state["events"] if e["node"] == "memory"]
    assert errors == ["embedding model unavailable", "database locked"]


@pytest.mark.parametrize("result, shown", [
    ([1, 2], "goal t1: [1, 2]"),
    ({"data": {"M1": 3}}, 'goal t1: {"M1": 3}'),
    ({"M1": 3}, 'goal t1: {"M1": 3}'),
    (0, "goal t1: 0"),
])
def test_unexpected_result_shapes_are_shown_not_fatal(run, result, shown):
    state = run({"planner": [ONE], "executor": [writes(result)],
                 "validator": [verdicts(t1="pass")]})
    assert state["answer"].startswith(shown)


@pytest.mark.parametrize("empty", [None, {}, [], {"answer": "", "data": None}])
def test_empty_results_are_retried(run, empty):
    state = run({"planner": [ONE], "executor": [writes(empty), writes({"answer": "second try"})],
                 "validator": [verdicts(t1="pass")]})
    assert state["answer"].startswith("second try")
    assert state["dag"]["t1"].attempts == 1


@pytest.mark.parametrize("reply", ['{"claims": []}', '{"claims": ["t1 fine"]}',
                                   '{"claims": "ok"}', "looks good",
                                   '{"claims": [{"task_id": "t9", "verdict": "pass"}]}'])
def test_unreviewed_results_never_look_validated(run, reply):
    state = run({"planner": [ONE], "executor": [writes({"answer": "computed"})],
                 "validator": [{"text": reply}]})
    assert [c.verdict for c in state["claims"]] == ["caveat"]
    assert "not statistically reviewed" in state["answer"]
    assert state["answer"].startswith("computed")


def test_unusable_plan_is_retried_with_the_reason(run):
    script = {"planner": [{"text": '{"tasks": [{"id": "t1"}]}', "input_tokens": 5}, ONE],
              "executor": [writes({"answer": "recovered"})], "validator": [verdicts(t1="pass")]}
    state = run(script)
    assert state["answer"].startswith("recovered")
    failed = next(e for e in state["events"] if e["node"] == "plan" and "error" in e)
    assert failed["retrying"] is True and failed["input_tokens"] == 5


def test_planning_failure_is_reported_after_the_retry(run):
    state = run({"planner": [{"text": "no idea"}, {"text": "still no idea"}]})
    assert state["answer"].startswith("Planning failed")


def test_oversized_plan_is_corrected_or_its_missing_steps_are_named(run):
    parts = [(f"t{i}", [], {}) for i in range(MAX_TASKS)]
    oversized = plan(*parts, ("combine", [f"t{i}" for i in range(MAX_TASKS)], {}))

    fixed = run({"planner": [oversized, ONE], "executor": [writes({"answer": "one step"})],
                 "validator": [verdicts(t1="pass")]})
    assert fixed["answer"].startswith("one step")

    trimmed = run({"planner": [oversized, oversized],
                   "executor": [writes({"answer": "part"})] * MAX_TASKS,
                   "validator": [verdicts(**{f"t{i}": "pass" for i in range(MAX_TASKS)})]})
    assert "these steps were not run: combine" in trimmed["answer"]


@pytest.mark.parametrize("tasks, problem", [
    ([{"id": "../../x", "goal": "g"}], "short plain name"),
    ([{"id": "a", "goal": "g"}, {"id": "a", "goal": "h"}], "Duplicate"),
    ([{"id": "a", "goal": " "}], "id and a goal"),
    (["a"], "id and a goal"),
    ([{"id": "a", "goal": "g", "depends_on": "b"}], "must be a list"),
])
def test_malformed_plans_raise_plan_errors(dataset, tasks, problem):
    llm = ReplayClient(None, script={"planner": [{"text": json.dumps({"tasks": tasks})}]})
    with pytest.raises(PlanError, match=problem):
        make_plan(llm, "q", dataset)


def test_exhausted_step_budget_names_the_steps_that_never_ran(run):
    state = run({"planner": [CHAIN], "executor": [writes({"answer": "base", "data": 7})]},
                budgets=Budgets(max_steps=2), validator_enabled=False)
    assert "Sub-tasks not run (step budget exhausted): ['t2']" in state["answer"]
    assert "base" in state["answer"]


def test_council_conclusion_is_marked_when_results_change_afterwards(run):
    support = {"text": json.dumps({
        "verdict": "support", "conclusion": "the answer is 1", "answer_key": "one",
        "evidence_refs": ["t1"], "risks": [], "confidence": 0.9,
        "recommended_action": "accept", "target_task_id": None, "instruction": ""})}
    council = {f"council_{name}": [support] for name in ("metric", "statistical", "data_quality")}

    def script(first, second):
        return {"planner": [ONE], "validator": [verdicts(t1="fail"), verdicts(t1="pass")],
                "executor": [writes({"answer": first}), writes({"answer": second})], **council}

    changed = run(script("1", "2"), council_mode="always")
    assert "[council: caveat]" in changed["answer"]
    assert "recomputed after this council review" in changed["answer"]

    unchanged = run(script("1", "1"), council_mode="always")
    assert "[council: consensus]" in unchanged["answer"]
