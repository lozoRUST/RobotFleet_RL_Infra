from __future__ import annotations
import dataclasses
from typing import Iterator, Protocol, runtime_checkable
from core.schemas.episode import EpisodeManifest
from core.schemas.frame import FrameRecord

@dataclasses.dataclass
class SampleSpec:
    task_ids: list[str]
    batch_size: int
    online_fraction: float
    max_policy_lag_steps: int

@runtime_checkable
class ReplayStore(Protocol):
    def add_episode(self, manifest: EpisodeManifest) -> None: ...
    def fetch_batch(self, spec: SampleSpec) -> list[FrameRecord]: ...
    def num_online_frames(self, task_id: str) -> int: ...
    def num_offline_frames(self, task_id: str) -> int: ...
