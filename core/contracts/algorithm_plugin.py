from __future__ import annotations
import dataclasses
from typing import Any, Protocol, runtime_checkable
from core.schemas.episode import EpisodeManifest
from core.schemas.specs import ModelCapability
from core.contracts.training_bridge import TrainableHandle, TrainStepOutput

@dataclasses.dataclass
class LossParts:
    total: float
    by_task: dict[str, float]
    extras: dict[str, Any]

@dataclasses.dataclass
class AlgorithmState:
    step: int
    extras: dict[str, Any]

@runtime_checkable
class AlgorithmPlugin(Protocol):
    name: str

    def required_sample_fields(self) -> set[str]: ...
    def required_model_capabilities(self) -> set[str]: ...
    def sampling_constraints(self) -> dict: ...
    def validate_capability(self, capability: ModelCapability) -> None: ...
    def initialize(self, trainable: TrainableHandle, cfg: dict) -> AlgorithmState: ...
    def compute_loss(self, trainable: TrainableHandle, batch: dict,
                     state: AlgorithmState, training_bridge: Any) -> LossParts: ...
    def on_episode_ingested(self, manifest: EpisodeManifest) -> dict: ...
