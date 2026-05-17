from __future__ import annotations
import asyncio
from typing import Any, Awaitable, Callable, Protocol, runtime_checkable

@runtime_checkable
class EventBus(Protocol):
    async def publish(self, topic: str, event: Any) -> None: ...
    async def subscribe(self, topic: str,
                        handler: Callable[[Any], Awaitable[None]]) -> None: ...
