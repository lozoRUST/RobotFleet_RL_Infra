from __future__ import annotations
import random
import threading
from collections import defaultdict
from core.schemas.episode import EpisodeManifest

class ReplayIndex:
    """Lightweight in-memory metadata index across all tasks."""
    def __init__(self):
        self._frame_counts: dict[str, int] = defaultdict(int)
        self._manifests: dict[str, list[EpisodeManifest]] = defaultdict(list)
        self._lock = threading.Lock()

    def add_episode(self, manifest: EpisodeManifest) -> None:
        with self._lock:
            self._frame_counts[manifest.task_id] += manifest.num_frames
            self._manifests[manifest.task_id].append(manifest)

    def total_frames(self, task_id: str) -> int:
        with self._lock:
            return self._frame_counts.get(task_id, 0)

    def list_tasks(self) -> list[str]:
        with self._lock:
            return list(self._frame_counts.keys())

    def get_manifests(self, task_id: str) -> list[EpisodeManifest]:
        with self._lock:
            return list(self._manifests.get(task_id, []))

    def num_intervention_frames(self, task_id: str) -> int:
        """Count total frames that are inside any InterventionSegment across all episodes for this task."""
        with self._lock:
            manifests = list(self._manifests.get(task_id, []))
        total = 0
        for manifest in manifests:
            for seg in manifest.intervention_segments:
                total += seg.end_frame - seg.start_frame
        return total

    def sample_interventions(self, task_id: str, n: int) -> list[EpisodeManifest]:
        """Return up to n randomly sampled manifests that have at least one intervention segment."""
        with self._lock:
            manifests = list(self._manifests.get(task_id, []))
        intervention_manifests = [m for m in manifests if len(m.intervention_segments) > 0]
        return random.sample(intervention_manifests, min(n, len(intervention_manifests)))
