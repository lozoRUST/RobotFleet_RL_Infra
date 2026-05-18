import asyncio
import pytest
import dataclasses
from unittest.mock import AsyncMock
from cloud.distribution.actor_fanout import ActorFanout
from cloud.ingestion.local_event_bus import LocalEventBus
from cloud.distribution.checkpoint_registry import CheckpointRegistry


def _make_stable_event():
    from core.schemas.events import CheckpointStableReadyEvent
    return CheckpointStableReadyEvent(
        checkpoint_id="ckpt-42",
        run_id="run-1",
        artifact_uri="/tmp/ckpt-42.pt",
    )


@pytest.mark.asyncio
async def test_fanout_publishes_to_actor_subjects():
    bus = LocalEventBus()
    actor_ids = ["actor-0", "actor-1", "actor-2"]
    fanout = ActorFanout(bus=bus, actor_ids=actor_ids)
    await fanout.start()

    received = {a: [] for a in actor_ids}
    for actor_id in actor_ids:
        async def make_handler(aid):
            async def handler(evt):
                received[aid].append(evt)
            return handler
        await bus.subscribe(f"actor.{actor_id}.checkpoint", await make_handler(actor_id))

    event = _make_stable_event()
    await bus.publish("checkpoint.stable.ready", dataclasses.asdict(event))

    # Each actor should have received one activation event
    for actor_id in actor_ids:
        assert len(received[actor_id]) == 1
        assert received[actor_id][0]["checkpoint_id"] == "ckpt-42"
        assert "artifact_uri" in received[actor_id][0]


@pytest.mark.asyncio
async def test_fanout_emits_checkpoint_activated_keys():
    bus = LocalEventBus()
    fanout = ActorFanout(bus=bus, actor_ids=["actor-0"])
    await fanout.start()

    activated = []
    async def capture(evt):
        activated.append(evt)
    await bus.subscribe("actor.actor-0.checkpoint", capture)

    event = _make_stable_event()
    await bus.publish("checkpoint.stable.ready", dataclasses.asdict(event))

    assert activated[0]["checkpoint_id"] == "ckpt-42"
    assert "artifact_uri" in activated[0]
