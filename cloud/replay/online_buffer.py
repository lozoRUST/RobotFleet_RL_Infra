from __future__ import annotations
import random
import threading
from collections import defaultdict
from core.schemas.episode import EpisodeManifest

class OnlineBuffer:
    """In-memory online episode buffer. Metadata only; payloads stay in object store."""
    def __init__(self):
        self._episodes: dict[str, list[EpisodeManifest]] = defaultdict(list)
        self._lock = threading.Lock()

    def add_episode(self, manifest: EpisodeManifest) -> None:
        with self._lock:
            self._episodes[manifest.task_id].append(manifest)

    def num_frames(self, task_id: str) -> int:
        with self._lock:
            return sum(m.num_frames for m in self._episodes.get(task_id, []))

    def sample(self, task_id: str, n: int) -> list[EpisodeManifest]:
        with self._lock:
            pool = list(self._episodes.get(task_id, []))
        if not pool:
            return []
        return random.choices(pool, k=n)

    def all_tasks(self) -> list[str]:
        with self._lock:
            return list(self._episodes.keys())
