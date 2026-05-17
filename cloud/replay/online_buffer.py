from __future__ import annotations
import random
from collections import defaultdict
from core.schemas.episode import EpisodeManifest

class OnlineBuffer:
    """In-memory online episode buffer. Metadata only; payloads stay in object store."""
    def __init__(self):
        self._episodes: dict[str, list[EpisodeManifest]] = defaultdict(list)

    def add_episode(self, manifest: EpisodeManifest) -> None:
        self._episodes[manifest.task_id].append(manifest)

    def num_frames(self, task_id: str) -> int:
        return sum(m.num_frames for m in self._episodes.get(task_id, []))

    def sample(self, task_id: str, n: int) -> list[EpisodeManifest]:
        pool = self._episodes.get(task_id, [])
        if not pool:
            return []
        return random.choices(pool, k=n)

    def all_tasks(self) -> list[str]:
        return list(self._episodes.keys())
