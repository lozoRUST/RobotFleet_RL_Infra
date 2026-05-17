from __future__ import annotations
import dataclasses
from core.schemas.events import EpisodeReadyEvent, EpisodeValidatedEvent, EpisodeRejectedEvent
from cloud.ingestion.episode_validator import EpisodeValidator
from cloud.ingestion.metadata_indexer import MetadataIndexer


class EventConsumer:
    """Subscribes to episode.ready events, validates, indexes, and re-publishes results."""

    def __init__(self, event_bus, validator: EpisodeValidator, indexer: MetadataIndexer):
        self._bus = event_bus
        self._validator = validator
        self._indexer = indexer
        self.validated_count: int = 0
        self.rejected_count: int = 0

    async def start(self) -> None:
        await self._bus.subscribe("episode.ready", self._on_event)

    async def _on_event(self, raw_event: dict) -> None:
        event = EpisodeReadyEvent(**raw_event)
        result = self._validator.validate(event)

        if isinstance(result, EpisodeValidatedEvent):
            self._indexer.index(result, event)
            self.validated_count += 1
            await self._bus.publish("episode.validated", dataclasses.asdict(result))
        elif isinstance(result, EpisodeRejectedEvent):
            self.rejected_count += 1
            await self._bus.publish("episode.rejected", dataclasses.asdict(result))
