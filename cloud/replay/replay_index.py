from __future__ import annotations
from collections import defaultdict
from core.schemas.episode import EpisodeManifest

class ReplayIndex:
    """Lightweight in-memory metadata index across all tasks."""
    def __init__(self):
        self._frame_counts: dict[str, int] = defaultdict(int)
        self._manifests: dict[str, list[EpisodeManifest]] = defaultdict(list)

    def add_episode(self, manifest: EpisodeManifest) -> None:
        self._frame_counts[manifest.task_id] += manifest.num_frames
        self._manifests[manifest.task_id].append(manifest)

    def total_frames(self, task_id: str) -> int:
        return self._frame_counts.get(task_id, 0)

    def list_tasks(self) -> list[str]:
        return list(self._frame_counts.keys())

    def get_manifests(self, task_id: str) -> list[EpisodeManifest]:
        return self._manifests.get(task_id, [])
