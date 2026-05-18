from __future__ import annotations
from typing import Any, Protocol, runtime_checkable
from core.schemas.checkpoint import CheckpointArtifact
from core.schemas.specs import ActionSpec, ObservationSpec
from core.contracts.training_bridge import TrainableHandle
from core.contracts.model_source_adapter import ModelSourceRef

class CompatibilityReport:
    def __init__(self, compatible: bool, issues: list[str]):
        self.compatible = compatible
        self.issues = issues

@runtime_checkable
class CheckpointCodec(Protocol):
    def export_for_actor(self, model: TrainableHandle, cfg: dict) -> CheckpointArtifact: ...
    def import_for_training(self, artifact: CheckpointArtifact, source: ModelSourceRef) -> TrainableHandle: ...
    def load_for_actor_runtime(self, artifact: CheckpointArtifact,
                                runtime_cfg: dict) -> Any:
        """Loads checkpoint artifact into a PolicyRuntime for actor-side inference.
        Distinct from import_for_training — actors never hold TrainableHandle."""
        ...
    def verify_compatibility(self, artifact: CheckpointArtifact,
                             action_spec: ActionSpec,
                             observation_spec: ObservationSpec) -> CompatibilityReport: ...
