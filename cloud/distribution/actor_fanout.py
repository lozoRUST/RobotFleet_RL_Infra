from __future__ import annotations
import dataclasses


class ActorFanout:
    """Subscribes to checkpoint.stable.ready events and fans out to per-actor subjects.

    On receiving CheckpointStableReadyEvent:
    - Publishes a CheckpointActivated message to actor.{actor_id}.checkpoint for each actor
    - Actors call PolicyRuntime.load_checkpoint(artifact_uri, checksum) at next episode boundary

    Note: Actors never call import_for_training — that is learner-only.
    """

    def __init__(self, bus, actor_ids: list[str]):
        self._bus = bus
        self._actor_ids = actor_ids

    async def start(self) -> None:
        """Subscribe to checkpoint stable events."""
        await self._bus.subscribe("checkpoint.stable.ready", self._on_stable_ready)

    async def _on_stable_ready(self, raw_event: dict) -> None:
        """Fan out checkpoint activation to each registered actor."""
        checkpoint_id = raw_event.get("checkpoint_id", "")
        artifact_uri = raw_event.get("artifact_uri", "")
        run_id = raw_event.get("run_id", "")

        activated_event = {
            "checkpoint_id": checkpoint_id,
            "artifact_uri": artifact_uri,
            "run_id": run_id,
            "event_type": "CheckpointActivated",
        }

        for actor_id in self._actor_ids:
            await self._bus.publish(f"actor.{actor_id}.checkpoint", activated_event)
