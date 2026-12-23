"""Planner agent: question + schema -> task DAG (as data, validated).

Validation matters: a small model can emit cycles, dangling deps, or 12 tasks.
We validate structurally (cycle check via topological sort) BEFORE anything
executes — a malformed plan is a planner failure, not an executor mystery."""
from __future__ import annotations

import re
from graphlib import CycleError, TopologicalSorter

from analyst.agents import prompts
from analyst.graph.state import DatasetManifest, TaskSpec
from analyst.llm.client import LLMClient
from analyst.llm.parsing import ModelOutputError, extract_json

MAX_TASKS = 5
MAX_PLAN_ATTEMPTS = 2
# Task ids become file names when results are handed to dependent tasks.
_TASK_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_ .\-]{0,63}")


class PlanError(RuntimeError):
    """An unusable plan. ``usage`` keeps the tokens it cost in the run's accounting."""

    usage: dict = {}


def is_cyclic(dag: dict[str, TaskSpec]) -> bool:
    try:
        # list() matters: static_order() is lazy and only raises when consumed
        list(TopologicalSorter({k: set(v.depends_on) for k, v in dag.items()}).static_order())
    except CycleError:
        return True
    return False


def make_plan(
    llm: LLMClient,
    question: str,
    dataset: DatasetManifest,
    memory_hits: list | None = None,
    feedback: str | None = None,
    allow_trim: bool = True,
) -> tuple[dict[str, TaskSpec], dict]:
    """``feedback`` is why the previous plan was unusable. An oversized plan is rejected
    while a retry remains (``allow_trim=False``): the step dropped by trimming is usually
    the last one, the one that combines the others into the answer."""
    memory_section = ""
    if memory_hits:
        hits_txt = "\n".join(
            f'- memory_id={h.id} (similarity {h.similarity}): goal="{h.goal}"'
            for h in memory_hits
        )
        memory_section = prompts.PLANNER_MEMORY.format(hits=hits_txt)
    user = prompts.PLANNER_USER.format(
        question=question, schema=dataset.schema_text(), memory_section=memory_section,
    )
    if feedback:
        user += prompts.PLANNER_FEEDBACK.format(feedback=feedback)
    resp = llm.complete(role="planner", system=prompts.PLANNER_SYSTEM, user=user)
    usage = {
        "model": resp.model,
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
    }
    try:
        dag, dropped = _parse_plan(resp.text, memory_hits or [], allow_trim)
    except PlanError as exc:
        exc.usage = usage
        raise
    if dropped:
        usage["dropped"] = dropped
    return dag, usage


def _parse_plan(
    text: str, memory_hits: list, allow_trim: bool
) -> tuple[dict[str, TaskSpec], list[str]]:
    try:
        tasks = extract_json(text).get("tasks")
    except ModelOutputError as e:
        raise PlanError(str(e)) from e
    if not tasks or not isinstance(tasks, list):
        raise PlanError(f"Planner emitted no tasks: {text[:300]}")
    if len(tasks) > MAX_TASKS and not allow_trim:
        raise PlanError(f"Plan has {len(tasks)} tasks; the maximum is {MAX_TASKS}")

    valid_hit_ids = {h.id for h in memory_hits}
    dag: dict[str, TaskSpec] = {}
    for t in tasks:
        if not isinstance(t, dict) or not t.get("id") or not str(t.get("goal") or "").strip():
            raise PlanError(f"Every task needs an id and a goal; got {str(t)[:200]}")
        task_id = str(t["id"])
        if not _TASK_ID.fullmatch(task_id):
            raise PlanError(f"Task id {task_id[:80]!r} must be a short plain name such as t1")
        if task_id in dag:
            raise PlanError(f"Duplicate task id {task_id!r}")
        depends_on = t.get("depends_on") or []
        if not isinstance(depends_on, list):
            raise PlanError(f"Task {task_id}: depends_on must be a list of task ids")
        kind = t.get("kind", "python")
        reuse_of = t.get("reuse_of")
        if kind == "reuse" and reuse_of not in valid_hit_ids:
            kind, reuse_of = "python", None  # hallucinated memory id -> recompute
        if kind not in ("python", "sql", "reuse"):
            kind = "python"
        dag[task_id] = TaskSpec(
            id=task_id,
            goal=str(t["goal"]),
            depends_on=[str(d) for d in depends_on],
            kind=kind,
            reuse_of=reuse_of if kind == "reuse" else None,
        )

    # Structural validation: no dangling deps, no cycles.
    for spec in dag.values():
        missing = [d for d in spec.depends_on if d not in dag]
        if missing:
            raise PlanError(f"Task {spec.id} depends on unknown task(s) {missing}")
    if is_cyclic(dag):
        raise PlanError("Planner produced a cyclic DAG")

    # Budgets over perfection: keep the first tasks whose inputs are also kept.
    kept: dict[str, TaskSpec] = {}
    for spec in dag.values():
        if len(kept) < MAX_TASKS and all(d in kept for d in spec.depends_on):
            kept[spec.id] = spec
    if len(dag) <= MAX_TASKS:
        return dag, []
    return kept, [task_id for task_id in dag if task_id not in kept]


def make_replan(
    llm: LLMClient,
    question: str,
    dataset: DatasetManifest,
    rejected: dict[str, TaskSpec],
    reason: str,
    known_ids: set[str],
) -> tuple[dict[str, TaskSpec], dict]:
    """Critic-triggered subtree replan: rewrite the rejected tasks IN PLACE.

    Ids are pinned so edges from the rest of the DAG stay valid — the planner
    changes what the tasks *do*, not the graph's shape (a deliberately bounded
    form of replanning; full-DAG restructuring costs more than it buys here)."""
    tasks_txt = "\n".join(
        f'- id={t.id}, depends_on={t.depends_on}, goal="{t.goal}"' for t in rejected.values()
    )
    resp = llm.complete(
        role="planner",
        system=prompts.REPLAN_SYSTEM,
        user=prompts.REPLAN_USER.format(
            question=question,
            schema=dataset.schema_text(),
            reason=reason,
            tasks=tasks_txt,
        ),
    )
    usage = {
        "model": resp.model,
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
    }
    try:
        raw = extract_json(resp.text)
    except ModelOutputError as e:
        raise PlanError(str(e)) from e
    tasks = raw.get("tasks")

    out: dict[str, TaskSpec] = {}
    for t in tasks if isinstance(tasks, list) else []:
        if not isinstance(t, dict):
            continue
        tid = str(t.get("id"))
        if tid not in rejected:
            continue  # planner may not invent new ids in replan mode
        old = rejected[tid]
        deps = t.get("depends_on", old.depends_on)
        deps = [str(d) for d in deps] if isinstance(deps, list) else old.depends_on
        if any(d not in known_ids for d in deps):
            deps = old.depends_on  # keep valid edges over hallucinated ones
        out[tid] = TaskSpec(
            id=tid,
            goal=str(t.get("goal", old.goal)),
            depends_on=deps,
            kind=t.get("kind", old.kind) if t.get("kind") in ("python", "sql") else old.kind,
            status="pending",
        )
    missing = set(rejected) - set(out)
    if missing:
        raise PlanError(f"Replan did not cover rejected task(s): {sorted(missing)}")
    return out, usage
