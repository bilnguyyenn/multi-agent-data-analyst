"""Event bus: how the worker's progress reaches WebSocket clients.

Two backends behind one interface (the same pattern as LLM providers and sandboxes —
by now this is the house style):

- RedisEventBus     — production: worker process publishes, API process subscribes.
  Survives the worker and API being different processes/containers (phase g).
- InProcessEventBus — dev/tests: plain asyncio queues. Lets the whole system run as
  ONE process with zero infrastructure (ANALYST_DEV_INPROCESS=1), which is also how
  the API test suite runs in CI.

Events are also APPENDED to the run store as they happen, so a client that connects
late (or reconnects) replays history first, then goes live — streaming is UX,
the store is truth (ARCHITECTURE.md §5).
"""
from __future__ import annotations

import asyncio
import json
import os
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import AsyncContextManager, AsyncIterator, Awaitable, Callable, Protocol

# Waits up to `timeout` seconds for the next event; None means none arrived in time.
NextEvent = Callable[[float], Awaitable[dict | None]]


class EventBus(Protocol):
    async def publish(self, run_id: str, event: dict) -> None: ...

    def listen(self, run_id: str) -> AsyncContextManager[NextEvent]:
        """Listening has started once the context is entered, so a caller can then read
        the stored history without missing an event published in between."""
        ...


class InProcessEventBus:
    def __init__(self):
        self._queues: dict[str, list[asyncio.Queue]] = defaultdict(list)

    async def publish(self, run_id: str, event: dict) -> None:
        for q in self._queues.get(run_id, []):
            q.put_nowait(event)

    @asynccontextmanager
    async def listen(self, run_id: str) -> AsyncIterator[NextEvent]:
        q: asyncio.Queue = asyncio.Queue()
        self._queues[run_id].append(q)

        async def next_event(timeout: float) -> dict | None:
            try:
                return await asyncio.wait_for(q.get(), timeout)
            except asyncio.TimeoutError:
                return None

        try:
            yield next_event
        finally:
            self._queues[run_id].remove(q)
            if not self._queues[run_id]:
                del self._queues[run_id]


class RedisEventBus:
    def __init__(self, url: str | None = None):
        import redis.asyncio as aioredis

        self.redis = aioredis.from_url(
            url or os.environ.get("REDIS_URL", "redis://localhost:6379")
        )

    @staticmethod
    def _channel(run_id: str) -> str:
        return f"analyst:run:{run_id}"

    async def publish(self, run_id: str, event: dict) -> None:
        await self.redis.publish(self._channel(run_id), json.dumps(event, default=str))

    @asynccontextmanager
    async def listen(self, run_id: str) -> AsyncIterator[NextEvent]:
        pubsub = self.redis.pubsub()
        await pubsub.subscribe(self._channel(run_id))
        # Consume the confirmation: until it arrives, a publish can still be missed.
        await pubsub.get_message(timeout=5)

        async def next_event(timeout: float) -> dict | None:
            msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=timeout)
            return json.loads(msg["data"]) if msg else None

        try:
            yield next_event
        finally:
            await pubsub.unsubscribe(self._channel(run_id))
            await pubsub.aclose()


def make_event_bus() -> EventBus:
    if os.environ.get("ANALYST_DEV_INPROCESS"):
        return InProcessEventBus()
    return RedisEventBus()
