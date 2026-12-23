"""What one analysis cost, derived from its own event log."""
from __future__ import annotations


def usage_summary(events: list[dict]) -> dict:
    """Model calls and tokens per agent. Reused and deterministic steps cost nothing
    and carry no model name, so they are not counted as calls."""
    by_agent: dict[str, dict[str, int]] = {}
    for event in events:
        if not event.get("model"):
            continue
        agent = by_agent.setdefault(event["node"], {"calls": 0, "tokens": 0})
        agent["calls"] += 1
        # Executors and reviewers log one total; planner and validator log both halves.
        agent["tokens"] += (event.get("tokens") or 0) + (
            (event.get("input_tokens") or 0) + (event.get("output_tokens") or 0)
        )
    return {
        "calls": sum(agent["calls"] for agent in by_agent.values()),
        "tokens": sum(agent["tokens"] for agent in by_agent.values()),
        "by_agent": by_agent,
    }
