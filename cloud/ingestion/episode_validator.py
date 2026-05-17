from __future__ import annotations
from core.schemas.events import EpisodeReadyEvent, EpisodeValidatedEvent, EpisodeRejectedEvent


class EpisodeValidator:
    """Validates an EpisodeReadyEvent against the object store."""

    def __init__(self, object_store):
        self._store = object_store

    def validate(self, event: EpisodeReadyEvent) -> EpisodeValidatedEvent | EpisodeRejectedEvent:
        # Check manifest exists
        if not self._store.exists(event.manifest_uri):
            return EpisodeRejectedEvent(
                episode_id=event.episode_id,
                run_id=event.run_id,
                reason="manifest not found",
            )

        # Check checksum
        actual_checksum = self._store.checksum(event.manifest_uri)
        if actual_checksum != event.manifest_checksum:
            return EpisodeRejectedEvent(
                episode_id=event.episode_id,
                run_id=event.run_id,
                reason="checksum mismatch",
            )

        # Check required fields
        if not event.episode_id or not event.run_id or not event.task_id or event.num_frames <= 0:
            return EpisodeRejectedEvent(
                episode_id=event.episode_id,
                run_id=event.run_id,
                reason="missing required fields",
            )

        return EpisodeValidatedEvent(
            episode_id=event.episode_id,
            run_id=event.run_id,
        )
