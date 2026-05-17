from __future__ import annotations
from core.schemas.checkpoint import CheckpointManifest

class CheckpointRegistry:
    def __init__(self):
        self._registry: dict[str, CheckpointManifest] = {}
        self._latest_stable: str | None = None

    def publish_candidate(self, manifest: CheckpointManifest) -> None:
        self._registry[manifest.checkpoint_id] = manifest

    def mark_stable(self, checkpoint_id: str) -> None:
        if checkpoint_id in self._registry:
            self._registry[checkpoint_id].rollout_status = "stable"
            self._latest_stable = checkpoint_id

    def get_latest_stable(self) -> CheckpointManifest | None:
        if self._latest_stable:
            return self._registry.get(self._latest_stable)
        return None

    def get(self, checkpoint_id: str) -> CheckpointManifest | None:
        return self._registry.get(checkpoint_id)
