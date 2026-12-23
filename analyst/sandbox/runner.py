"""Sandbox contract + backend selection.

Contract with generated code (kept brutally simple so small local models can follow it):

- Dataset CSVs are at /data (read-only). Code may use pandas or duckdb.
- Code MUST write its final answer as JSON to ./result.json (cwd is writable).
- stdout/stderr are captured but truncated; result.json > 256 KB is a contract
  violation (an "answer" that big is a data dump, not an answer).

Failure taxonomy (each maps to different handling upstream — ARCHITECTURE.md §4):
  ok | timeout | oom_or_killed | error | contract_violation
Deterministic failures (error/timeout) bounce back to the EXECUTOR with the traceback
(that's a bug-fix loop); only clean results ever reach the CRITIC (that's a review loop).
"""
from __future__ import annotations

import json
import math
import os
import re
import signal
import stat
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable, Protocol

from analyst.graph.state import ExecutionOutcome

RESULT_MAX_BYTES = 256 * 1024
STREAM_MAX_CHARS = 10_000
STREAM_HEAD_BYTES = 2_000  # the rest of the allowance keeps the END: tracebacks live there
_SAFE_DEP_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_ .\-]{0,63}")


class SandboxRunner(Protocol):
    def run(
        self,
        code: str,
        dataset_dir: Path,
        timeout_s: int = 60,
        deps: dict[str, Any] | None = None,
    ) -> ExecutionOutcome:
        """deps: dependency task results, materialized as read-only JSON files
        at $DEPS_DIR/<task_id>.json inside the sandbox. Added after a live run
        where the model ASSUMED file-based handoff existed and wrote code to
        read a dependency from disk — the fix was to make its assumption true."""
        ...


def write_deps(work: Path, deps: dict[str, Any] | None) -> Path:
    """Shared by all backends: materialize dependency results as files."""
    deps_dir = work / "deps"
    deps_dir.mkdir()
    deps_dir.chmod(0o755)
    for tid, payload in (deps or {}).items():
        # Task ids come from a model. One like "../../x" would write on the HOST,
        # outside the exchange directory, before any container isolation applies.
        if not _SAFE_DEP_NAME.fullmatch(tid):
            raise ValueError(f"unsafe dependency task id {tid!r}")
        f = deps_dir / f"{tid}.json"
        f.write_text(json.dumps(payload))
        f.chmod(0o644)
    return deps_dir


def make_runner(backend: str | None = None) -> SandboxRunner:
    backend = backend or os.environ.get("ANALYST_SANDBOX", "docker")
    if backend == "docker":
        from analyst.sandbox.docker_backend import DockerRunner

        return DockerRunner()
    if backend == "subprocess":
        from analyst.sandbox.subprocess_backend import SubprocessRunner

        return SubprocessRunner()
    raise ValueError(f"Unknown sandbox backend {backend!r}")


class _BoundedStream:
    """Drain a pipe completely while keeping only its beginning and end.

    ``capture_output=True`` buffers everything in the parent, so generated code that
    prints in a loop could exhaust the memory of the process the sandbox protects.
    """

    def __init__(self, pipe) -> None:
        self._pipe = pipe
        self._head = b""
        self._tail = b""
        self._total = 0
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        keep = STREAM_MAX_CHARS - STREAM_HEAD_BYTES
        try:
            while chunk := self._pipe.read1(65536):
                self._total += len(chunk)
                room = STREAM_HEAD_BYTES - len(self._head)
                if room > 0:
                    self._head, chunk = self._head + chunk[:room], chunk[room:]
                self._tail = (self._tail + chunk)[-keep:]
        except (OSError, ValueError):
            pass  # pipe closed underneath us after a kill

    def text(self) -> str:
        self._thread.join(timeout=5)
        if not self._thread.is_alive():
            self._pipe.close()
        dropped = self._total - len(self._head) - len(self._tail)
        middle = f"\n[sandbox] ... {dropped} bytes omitted ...\n" if dropped > 0 else ""
        return (self._head.decode(errors="replace") + middle
                + self._tail.decode(errors="replace"))


def run_bounded(
    cmd: list[str],
    timeout_s: float,
    on_abandon: Callable[[], None] | None = None,
    **popen_kwargs: Any,
) -> tuple[int | None, str, str]:
    """Run a command with bounded output. Returns (returncode, stdout, stderr);
    returncode is None on timeout.

    The child leads its own process group, which is always killed at the end. Without
    that, a background process started by generated code outlives the timeout and
    keeps the output pipes (and therefore this call) open. ``on_abandon`` runs when the
    command is given up on (timeout or Ctrl-C) for work that killing it cannot stop.
    """
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL, start_new_session=True, **popen_kwargs,
    )
    stdout, stderr = _BoundedStream(proc.stdout), _BoundedStream(proc.stderr)
    try:
        returncode: int | None = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        returncode = None
        if on_abandon is not None:
            on_abandon()
    except BaseException:
        if on_abandon is not None:
            on_abandon()
        raise
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # the whole group already exited
        proc.wait()
    return returncode, stdout.text(), stderr.text()


def _json_safe(value: Any) -> Any:
    """Replace NaN/Infinity with null: they are not JSON, and one of them would make
    the saved run unreadable for browsers and for the API's strict encoder."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _read_result(path: Path) -> Any:
    """Read result.json without trusting what generated code left at that path.

    The file is written inside the sandbox but read on the host. A symlink would be
    resolved HERE, handing any host-readable JSON file to the model; a FIFO would
    block this process forever. Only a regular, bounded file is accepted.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        raise ValueError("result.json was not written") from None
    except OSError:
        raise ValueError("result.json must be a regular file") from None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError("result.json must be a regular file")
    with os.fdopen(fd, "rb") as handle:
        raw = handle.read(RESULT_MAX_BYTES + 1)
    if len(raw) > RESULT_MAX_BYTES:
        raise ValueError(f"result.json exceeds {RESULT_MAX_BYTES} bytes")
    try:
        return _json_safe(json.loads(raw.decode("utf-8")))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"result.json is not valid JSON: {exc}") from None


def collect_result(out_dir: Path, stdout: str, stderr: str, duration: float) -> ExecutionOutcome:
    """Shared post-run contract enforcement for all backends."""
    try:
        result = _read_result(out_dir / "result.json")
    except ValueError as exc:
        return ExecutionOutcome(
            status="contract_violation",
            stdout=stdout,
            stderr=f"{stderr}\n[contract] {exc}",
            duration_s=duration,
        )
    return ExecutionOutcome(
        status="ok", stdout=stdout, stderr=stderr, result=result, duration_s=duration
    )
