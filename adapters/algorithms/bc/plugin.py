from __future__ import annotations
from typing import Any
from core.contracts.algorithm_plugin import AlgorithmPlugin, LossParts, AlgorithmState
from core.contracts.training_bridge import TrainableHandle
from core.schemas.specs import ModelCapability
from core.schemas.episode import EpisodeManifest

class BCPlugin:
    """Behavioral Cloning algorithm plugin."""

    name = "bc"

    def __init__(self, cfg: dict):
        self.config = cfg

    def required_sample_fields(self) -> set[str]:
        """BC requires observation and action pairs."""
        return {"observation", "action"}

    def required_model_capabilities(self) -> set[str]:
        """BC requires supervised loss support."""
        return {"supports_supervised_loss"}

    def sampling_constraints(self) -> dict:
        """No special sampling constraints for BC."""
        return {}

    def validate_capability(self, capability: ModelCapability) -> None:
        """Ensure the model supports supervised loss."""
        if not capability.supports_supervised_loss:
            raise ValueError("BC requires model to support supervised loss")

    def initialize(self, trainable: TrainableHandle, cfg: dict) -> AlgorithmState:
        """Initialize BC training state."""
        return AlgorithmState(
            step=0,
            metadata={"config": cfg}
        )

    def compute_loss(self, trainable: TrainableHandle, batch: dict,
                     state: AlgorithmState, training_bridge: Any) -> LossParts:
        """Compute supervised loss for BC."""
        return training_bridge.forward_for_supervised_loss(trainable, batch)

    def on_episode_ingested(self, manifest: EpisodeManifest) -> dict:
        """Called when episode data is ingested."""
        return {}
