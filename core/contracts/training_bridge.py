from __future__ import annotations
from typing import Any, Protocol, runtime_checkable
from core.contracts.model_source_adapter import ModelSourceRef

class TrainableHandle:
    """Opaque handle to a trainable model. Adapters subclass this."""
    pass

class ParameterGroup:
    def __init__(self, name: str, params: Any, lr: float):
        self.name = name
        self.params = params
        self.lr = lr

class TrainStepOutput:
    def __init__(self, loss_total: float, loss_by_task: dict[str, float],
                 loss_by_source: dict[str, float], global_step: int):
        self.loss_total = loss_total
        self.loss_by_task = loss_by_task
        self.loss_by_source = loss_by_source
        self.global_step = global_step

@runtime_checkable
class TrainingBridge(Protocol):
    def build_trainable_model(self, source: ModelSourceRef, cfg: dict) -> TrainableHandle: ...
    def forward_for_supervised_loss(self, model: TrainableHandle, batch: dict) -> "LossParts": ...
    def optimizer_step(self, loss: "LossParts") -> TrainStepOutput: ...
    def trainable_parameter_groups(self, cfg: dict) -> list[ParameterGroup]: ...
