import asyncio
import pytest
from cloud.ingestion.local_event_bus import LocalEventBus


@pytest.mark.asyncio
async def test_local_bus_pubsub_roundtrip():
    bus = LocalEventBus()
    received = []

    async def handler(event):
        received.append(event)

    await bus.subscribe("episode.ready", handler)
    await bus.publish("episode.ready", {"episode_id": "ep-1"})
    assert len(received) == 1
    assert received[0]["episode_id"] == "ep-1"


@pytest.mark.asyncio
async def test_local_bus_multiple_subscribers():
    bus = LocalEventBus()
    calls_a, calls_b = [], []

    async def h_a(evt):
        calls_a.append(evt)

    async def h_b(evt):
        calls_b.append(evt)

    await bus.subscribe("ep.ready", h_a)
    await bus.subscribe("ep.ready", h_b)
    await bus.publish("ep.ready", {"x": 1})
    assert len(calls_a) == 1
    assert len(calls_b) == 1


@pytest.mark.asyncio
async def test_local_bus_no_handler_no_error():
    bus = LocalEventBus()
    # Publishing to a topic with no subscribers should not raise
    await bus.publish("unknown.topic", {"data": 42})


@pytest.mark.asyncio
async def test_nats_bus_connect_disconnect(monkeypatch):
    """Verify NATSEventBus connect/disconnect without a real NATS server."""
    from cloud.ingestion.nats_event_bus import NATSEventBus
    from unittest.mock import AsyncMock, MagicMock

    mock_nc = MagicMock()
    mock_nc.is_closed = False
    mock_nc.drain = AsyncMock()

    import nats as nats_module
    monkeypatch.setattr(nats_module, "connect", AsyncMock(return_value=mock_nc))

    bus = NATSEventBus()
    await bus.connect(["nats://localhost:4222"])
    assert bus._nc is mock_nc
    await bus.disconnect()
    mock_nc.drain.assert_called_once()
