from __future__ import annotations
import json
import dataclasses
from cloud.replay.object_store import LocalObjectStore
from core.schemas.episode import EpisodeManifest, InterventionSegment
from core.schemas.events import EpisodeReadyEvent
from actor.edge_client.local_wal import LocalWAL


class EpisodeUploader:
    def __init__(self, object_store: LocalObjectStore, wal: LocalWAL):
        self.store = object_store
        self.wal = wal

    def upload(self, manifest: EpisodeManifest) -> EpisodeReadyEvent:
        self.wal.append(manifest)
        key = f"episodes/{manifest.run_id}/{manifest.task_id}/{manifest.episode_id}/manifest.json"
        payload = json.dumps(dataclasses.asdict(manifest), default=str).encode()
        self.store.put(key, payload)
        self.wal.mark_done(manifest.episode_id)
        return EpisodeReadyEvent(
            episode_id=manifest.episode_id,
            run_id=manifest.run_id,
            task_id=manifest.task_id,
            actor_id=manifest.actor_id,
            checkpoint_id=manifest.checkpoint_id,
            policy_version=manifest.policy_version,
            num_frames=manifest.num_frames,
            manifest_uri=key,
            success=manifest.success,
            manifest_checksum=self.store.checksum(key),
            payload_checksum=manifest.payload_checksum,
            schema_version=manifest.schema_version,
        )


def retry_pending_uploads(store, wal) -> int:
    """Replay all WAL-pending manifests. Returns count of replayed episodes."""
    pending = wal.list_pending()
    replayed = 0
    for path in pending:
        with open(path) as f:
            d = json.load(f)
        # Reconstruct InterventionSegment objects from dicts
        d["intervention_segments"] = [
            InterventionSegment(**s) for s in d.get("intervention_segments", [])
        ]
        manifest = EpisodeManifest(**d)
        key = f"episodes/{manifest.run_id}/{manifest.task_id}/{manifest.episode_id}/manifest.json"
        payload = json.dumps(dataclasses.asdict(manifest), default=str).encode()
        store.put(key, payload)
        wal.mark_done(manifest.episode_id)
        replayed += 1
    return replayed
