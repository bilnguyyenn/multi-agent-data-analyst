"""FastAPI application — async throughout, and the API process NEVER runs agent
graphs (ARCHITECTURE.md §5): it enqueues work and streams progress.

Two execution paths, chosen by env:
- default: enqueue onto arq (Redis). The worker (worker.py) executes.
- ANALYST_DEV_INPROCESS=1: run in a background thread of this process, publish
  over in-memory queues. Zero infrastructure — this is `make dev` and CI.

WebSocket contract: on connect, the client first receives REPLAYED history from the
run store (late joiners and reconnects see the whole story), then live events until
"stream_end". Streaming is UX; the store is truth: while no event arrives, the stream
re-reads the store, so a lost message or a dead worker cannot leave a client waiting.

Run it:  ANALYST_DEV_INPROCESS=1 uvicorn analyst.api.app:app --reload
"""
from __future__ import annotations

import asyncio
import csv
import json
import os
import shutil
import time
import uuid
from io import StringIO
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from analyst.api.events import make_event_bus
from analyst.api.pgstore import make_run_store
from analyst.api.runner import execute_run, new_run_id
from analyst.api.operations import lifespan, router as operations_router
from analyst.data import build_manifest, dataset_content_hash
from analyst.followups import build_context
from analyst.reporting import render_report, report_payload

app = FastAPI(title="analyst", version="0.1.0", lifespan=lifespan)
app.include_router(operations_router)
app.add_middleware(  # dev: vite serves the UI from :5173
    CORSMiddleware, allow_origins=["http://localhost:5173"],
    allow_methods=["*"], allow_headers=["*"],
)

store = make_run_store()  # Postgres if ANALYST_DB_URL set, JSON files otherwise
bus = make_event_bus()

MAX_DATASET_FILES = 12
MAX_DATASET_BYTES = 20 * 1024 * 1024
ACTIVE = ("queued", "running")
STREAM_CHECK_S = 5.0  # how long a silent stream waits before re-reading the store


class CreateRun(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    data_dir: str = "data/sample"
    provider: str | None = None
    sandbox: str | None = None
    timeout: int = Field(default=60, ge=1, le=600)
    # The end-to-end ablation found that the critic added no accuracy and produced
    # false alarms on half of sound analyses. Keep it available for experiments,
    # but ship the evidence-backed path by default.
    no_critic: bool = True
    no_validator: bool = False
    no_council: bool = False
    council_mode: Literal["off", "adaptive", "always"] = "off"
    no_memory: bool = False

    @field_validator("question")
    @classmethod
    def meaningful_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("enter a question")
        return value.strip()


class DatasetFile(BaseModel):
    name: str
    content: str


class CreateDataset(BaseModel):
    files: list[DatasetFile]


class FollowupRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def meaningful_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("enter a follow-up question")
        return value.strip()


@app.post("/datasets", status_code=201)
async def create_dataset(req: CreateDataset):
    """Persist a small collection of browser-uploaded CSVs for one local run.

    JSON text upload avoids a multipart dependency and keeps the single-user demo
    self-contained. Filenames, count, total size, headers, and parseability are
    validated before the directory becomes available to the analysis worker.
    """
    if not req.files:
        raise HTTPException(400, "select at least one CSV file")
    if len(req.files) > MAX_DATASET_FILES:
        raise HTTPException(400, f"at most {MAX_DATASET_FILES} CSV files per dataset")
    total_bytes = sum(len(f.content.encode("utf-8")) for f in req.files)
    if total_bytes > MAX_DATASET_BYTES:
        raise HTTPException(413, "dataset exceeds the 20 MB upload limit")

    names: set[str] = set()
    for uploaded in req.files:
        safe_name = Path(uploaded.name).name
        if safe_name != uploaded.name or not safe_name.lower().endswith(".csv"):
            raise HTTPException(400, f"invalid CSV filename: {uploaded.name!r}")
        normalized = safe_name.casefold()
        if normalized in names:
            raise HTTPException(400, f"duplicate filename: {safe_name}")
        names.add(normalized)
        try:
            rows = csv.reader(StringIO(uploaded.content))
            header = next(rows)
            if not header or any(not column.strip() for column in header):
                raise ValueError("header contains an empty column name")
            next(rows, None)  # force the parser to consume at least one data row
        except (csv.Error, StopIteration, ValueError) as exc:
            raise HTTPException(400, f"invalid CSV {safe_name}: {exc}") from exc

    dataset_id = uuid.uuid4().hex[:12]
    upload_root = Path(os.environ.get("ANALYST_UPLOAD_DIR", ".analyst_uploads"))
    dataset_dir = (upload_root / dataset_id).resolve()
    dataset_dir.mkdir(parents=True, exist_ok=False)
    try:
        for uploaded in req.files:
            (dataset_dir / uploaded.name).write_text(uploaded.content)
        manifest = build_manifest(dataset_dir)
    except Exception as exc:
        shutil.rmtree(dataset_dir, ignore_errors=True)
        raise HTTPException(400, f"could not load dataset: {exc}") from exc

    return {
        "dataset_id": dataset_id,
        "data_dir": str(dataset_dir),
        "tables": [
            {"name": table.name, "rows": table.row_count, "columns": list(table.columns)}
            for table in manifest.tables
        ],
        "content_hash": manifest.content_hash,
        "data_quality_report": manifest.quality_report.model_dump()
        if manifest.quality_report is not None
        else None,
    }


@app.post("/runs", status_code=202)
async def create_run(req: CreateRun):
    options = req.model_dump(exclude={"question", "data_dir"})
    return await _start_run(req.question, req.data_dir, options)


@app.post("/runs/{parent_run_id}/followups", status_code=202)
async def create_followup(parent_run_id: str, req: FollowupRequest):
    parent = store.read(parent_run_id)
    if parent is None:
        raise HTTPException(404, f"no run {parent_run_id}")
    try:
        context = build_context(parent)
        current_hash = await asyncio.to_thread(dataset_content_hash, parent["data_dir"])
    except (ValueError, OSError, KeyError) as exc:
        raise HTTPException(409, f"cannot start follow-up: {exc}") from exc
    if current_hash != context.dataset_hash:
        raise HTTPException(409, "the dataset changed since this analysis; start a new analysis")
    # Inherit reviewed execution options, never arbitrary fields from a prior job.
    options = {key: value for key, value in (parent.get("options") or {}).items()
               if key in CreateRun.model_fields and key not in {"question", "data_dir"}}
    options.update(expected_dataset_hash=context.dataset_hash, followup_context=context.model_dump())
    return await _start_run(req.question, parent["data_dir"], options)


async def _start_run(question: str, data_dir: str, options: dict):
    run_id = new_run_id()
    store.create(run_id, question, data_dir, options)
    if options.get("followup_context"):
        store.update(run_id, parent_run_id=options["followup_context"]["parent_run_id"],
                     followup_context=options["followup_context"])

    if os.environ.get("ANALYST_DEV_INPROCESS"):
        # This process does the work, so the run dies with it; see _load_run.
        store.update(run_id, owner_pid=os.getpid())
        loop = asyncio.get_running_loop()

        def publish(event: dict) -> None:  # worker thread -> event loop, safely
            asyncio.run_coroutine_threadsafe(bus.publish(run_id, event), loop)

        loop.run_in_executor(
            None, execute_run, run_id, question, data_dir, options,
            store, publish,
        )
    else:
        from arq import create_pool
        from arq.connections import RedisSettings
        from redis.exceptions import RedisError

        try:
            pool = await create_pool(
                RedisSettings.from_dsn(os.environ.get("REDIS_URL", "redis://localhost:6379"))
            )
            await pool.enqueue_job("run_analysis", run_id, question, data_dir, options)
            await pool.aclose()
        except (RedisError, OSError, asyncio.TimeoutError) as exc:
            message = ("the job queue (Redis) is not reachable; start it, or set "
                       "ANALYST_DEV_INPROCESS=1 to run without a queue")
            store.update(run_id, status="error", finished_at=time.time(),
                         answer=f"run not started: {message}")
            raise HTTPException(503, message) from exc

    return {"run_id": run_id, "status": "queued"}


def _process_is_gone(pid: int | None) -> bool:
    if pid is None or pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)  # signal 0 only checks that the process exists
    except ProcessLookupError:
        return True
    except OSError:
        pass
    return False


def _load_run(run_id: str) -> dict | None:
    """Read a run, first closing one whose server process stopped underneath it.
    Nothing will ever finish such a run, and clients would wait on it forever."""
    run = store.read(run_id)
    if run and run["status"] in ACTIVE and _process_is_gone(run.get("owner_pid")):
        store.update(run_id, status="error", finished_at=time.time(),
                     answer="run interrupted: the server stopped before this analysis "
                            "finished. Ask the question again to rerun it.")
        run = store.read(run_id)
    return run


@app.get("/runs")
async def list_runs():
    return [
        {**run, "status": (_load_run(run["run_id"]) or run)["status"]}
        if run["status"] in ACTIVE else run
        for run in store.list_runs()
    ]


@app.get("/runs/{run_id}")
async def get_run(run_id: str):
    run = _load_run(run_id)
    if run is None:
        raise HTTPException(404, f"no run {run_id}")
    return run


@app.post("/runs/{run_id}/cancel", status_code=202)
async def cancel_run(run_id: str):
    """Stop spending on a run. It takes effect between steps: a model call or sandbox
    already in progress completes first, and finished steps are kept."""
    run = _load_run(run_id)
    if run is None:
        raise HTTPException(404, f"no run {run_id}")
    if run["status"] not in ACTIVE:
        raise HTTPException(409, f"this run already ended ({run['status']})")
    store.update(run_id, cancel_requested=True)
    return {"run_id": run_id, "status": "stopping"}


@app.get("/runs/{run_id}/report")
async def export_run_report(run_id: str, format: Literal["html", "json"] = "html"):
    run = store.read(run_id)
    if run is None:
        raise HTTPException(404, f"no run {run_id}")
    try:
        payload = report_payload(run)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    content = (render_report(payload) if format == "html"
               else json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    return Response(
        content=content, media_type="text/html" if format == "html" else "application/json",
        headers={
            "Content-Disposition": f'attachment; filename="analysis-report.{format}"',
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
                                       "base-uri 'none'; form-action 'none'",
        },
    )


def _event_key(event: dict) -> str:
    return json.dumps(event, sort_keys=True, default=str)


@app.websocket("/runs/{run_id}/stream")
async def stream_run(ws: WebSocket, run_id: str):
    if _load_run(run_id) is None:
        await ws.close(code=4404)
        return
    await ws.accept()
    try:
        # Listen BEFORE reading history. In the other order, a run that ended in
        # between was never announced, and the client waited forever.
        async with bus.listen(run_id) as next_event:
            run = _load_run(run_id)
            await ws.send_json({"type": "replay", "run": run})
            # The overlap can deliver an event twice: once replayed, once live.
            replayed = {_event_key(e) for e in run["events"]}
            while run["status"] in ACTIVE:
                event = await next_event(STREAM_CHECK_S)
                if event is None:
                    run = _load_run(run_id) or run
                    if run["status"] not in ACTIVE:
                        await ws.send_json({"type": "replay", "run": run})
                    continue
                if event.get("type") == "node_update":
                    event = {**event, "new_events": [
                        e for e in event["new_events"] if _event_key(e) not in replayed]}
                await ws.send_json(event)
                if event.get("type") == "stream_end":
                    return
            await ws.send_json({"type": "stream_end"})
    except WebSocketDisconnect:
        pass
