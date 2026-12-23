"""What the host accepts back from generated code, which is untrusted by definition."""
import os
import subprocess
import time
from pathlib import Path

import pytest

from analyst.sandbox.docker_backend import DockerRunner
from analyst.sandbox.runner import (
    RESULT_MAX_BYTES,
    STREAM_MAX_CHARS,
    collect_result,
    make_runner,
    write_deps,
)


@pytest.fixture()
def sandbox(monkeypatch):
    monkeypatch.setenv("ANALYST_SANDBOX", "subprocess")
    return make_runner("subprocess")


def test_symlinked_result_cannot_read_a_host_file(tmp_path):
    secret = tmp_path / "host.json"
    secret.write_text('{"token": "host-only"}')
    out = tmp_path / "out"
    out.mkdir()
    (out / "result.json").symlink_to(secret)

    outcome = collect_result(out, "", "", 0.0)

    assert outcome.status == "contract_violation"
    assert outcome.result is None
    assert "regular file" in outcome.stderr


def test_non_file_results_are_rejected_without_blocking(tmp_path):
    fifo, directory = tmp_path / "fifo", tmp_path / "directory"
    fifo.mkdir()
    directory.mkdir()
    os.mkfifo(fifo / "result.json")  # an ordinary read would wait forever for a writer
    (directory / "result.json").mkdir()

    for out in (fifo, directory):
        outcome = collect_result(out, "", "", 0.0)
        assert outcome.status == "contract_violation"
        assert "regular file" in outcome.stderr


@pytest.mark.parametrize("content, message", [
    (None, "was not written"),
    (b"\xff\xfe", "not valid JSON"),
    (b"{oops", "not valid JSON"),
    (b"[" * 100_000, "not valid JSON"),
    (b'"' + b"x" * RESULT_MAX_BYTES + b'"', "exceeds"),
])
def test_bad_results_are_retryable_violations(tmp_path, content, message):
    if content is not None:
        (tmp_path / "result.json").write_bytes(content)
    outcome = collect_result(tmp_path, "", "", 0.0)
    assert outcome.status == "contract_violation"
    assert message in outcome.stderr


def test_non_finite_numbers_become_null(tmp_path):
    (tmp_path / "result.json").write_text('{"data": [1.5, NaN, {"x": -Infinity}, 1e999]}')
    assert collect_result(tmp_path, "", "", 0.0).result == {"data": [1.5, None, {"x": None}, None]}


@pytest.mark.parametrize("task_id", ["../../escape", "/abs", "a/b", "", ".hidden"])
def test_dependency_names_cannot_leave_the_exchange_directory(tmp_path, task_id):
    with pytest.raises(ValueError, match="unsafe dependency"):
        write_deps(tmp_path, {task_id: 1})
    assert [p.name for p in tmp_path.rglob("*")] == ["deps"]


def test_noisy_output_is_bounded_and_keeps_the_error(sandbox, tmp_path):
    code = "import sys\nsys.stderr.write('noise' * 100_000)\nraise ValueError('the real cause')"
    outcome = sandbox.run(code, tmp_path)
    assert outcome.status == "error"
    assert "the real cause" in outcome.stderr
    assert "bytes omitted" in outcome.stderr
    assert len(outcome.stderr) < STREAM_MAX_CHARS + 200


def test_timeout_also_stops_background_processes(sandbox, tmp_path):
    marker = tmp_path / "pid"
    code = (
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(marker)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(60)\n"
    )
    start = time.monotonic()
    outcome = sandbox.run(code, tmp_path, timeout_s=3)
    assert outcome.status == "timeout"
    assert time.monotonic() - start < 15  # the child holds the pipes open; do not wait on it
    pid = int(marker.read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                               capture_output=True, text=True).stdout.strip()
        if not state or state.startswith("Z"):
            return
        time.sleep(0.05)
    pytest.fail("the background process survived the timeout")


def test_docker_command_keeps_every_isolation_flag(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, timeout_s, on_abandon=None, **kwargs):
        seen["cmd"] = cmd
        return 137, "", ""

    monkeypatch.setattr(DockerRunner, "_preflight", lambda self: None)
    monkeypatch.setattr("analyst.sandbox.docker_backend.run_bounded", fake_run)
    monkeypatch.setenv("ANALYST_EXEC_TMP", str(tmp_path / "exec"))

    outcome = DockerRunner().run("pass", Path(tmp_path))

    command = " ".join(seen["cmd"])
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "--user 65534:65534",
                 "--security-opt no-new-privileges", "--pids-limit 128", "--memory 1g",
                 "--ulimit fsize=", ":/data:ro", ":/deps:ro",
                 # ends the container even if the process that started it has died
                 "timeout --signal=KILL 70 python"):
        assert flag in command
    assert outcome.status == "oom_or_killed"
    assert list((tmp_path / "exec").iterdir()) == []
