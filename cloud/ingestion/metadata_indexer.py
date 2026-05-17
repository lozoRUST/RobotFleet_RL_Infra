from __future__ import annotations
import json
from core.schemas.episode import EpisodeManifest, InterventionSegment
from core.schemas.events import EpisodeValidatedEvent, EpisodeReadyEvent


class MetadataIndexer:
    """Loads manifest from object store and adds it to the replay index."""

    def __init__(self, object_store, replay_index):
        self._store = object_store
        self._index = replay_index

    def index(self, validated_event: EpisodeValidatedEvent, ready_event: EpisodeReadyEvent) -> None:
        raw = self._store.get(ready_event.manifest_uri)
        data = json.loads(raw.decode())

        # Reconstruct intervention_segments from list of dicts
        intervention_segments = [
            InterventionSegment(**seg) for seg in data.get("intervention_segments", [])
        ]
        data["intervention_segments"] = intervention_segments

        manifest = EpisodeManifest(**data)
        self._index.add_episode(manifest)
