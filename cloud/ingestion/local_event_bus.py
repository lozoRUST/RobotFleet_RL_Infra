from __future__ import annotations
from collections import defaultdict
from typing import Any, Awaitable, Callable


class LocalEventBus:
    """In-memory event bus for unit tests. Async interface, sync delivery."""

    def __init__(self):
        self._handlers: dict[str, list[Callable[[Any], Awaitable[None]]]] = defaultdict(list)

    async def publish(self, topic: str, event: Any) -> None:
        for handler in self._handlers.get(topic, []):
            await handler(event)

    async def subscribe(self, topic: str, handler: Callable[[Any], Awaitable[None]]) -> None:
        self._handlers[topic].append(handler)
