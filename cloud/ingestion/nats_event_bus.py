from __future__ import annotations
import json
from typing import Any, Awaitable, Callable
import nats


class NATSEventBus:
    """Production event bus backed by NATS. Requires connect() before use."""

    def __init__(self):
        self._nc = None

    async def connect(self, servers: list[str] = None) -> None:
        self._nc = await nats.connect(servers or ["nats://localhost:4222"])

    async def disconnect(self) -> None:
        if self._nc and not self._nc.is_closed:
            await self._nc.drain()

    async def publish(self, topic: str, event: Any) -> None:
        payload = json.dumps(event, default=str).encode()
        await self._nc.publish(topic, payload)

    async def subscribe(self, topic: str, handler: Callable[[Any], Awaitable[None]]) -> None:
        async def _wrapper(msg):
            event = json.loads(msg.data.decode())
            await handler(event)
        await self._nc.subscribe(topic, cb=_wrapper)
