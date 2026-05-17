import torch, torch.nn as nn
from core.contracts.model_source_adapter import ModelSourceRef
from core.contracts.training_bridge import TrainableHandle, TrainStepOutput, ParameterGroup
from core.contracts.algorithm_plugin import LossParts

class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(7, 7)

    def forward(self, x):
        return self.linear(x)

class DummyTrainableHandle(TrainableHandle):
    def __init__(self, model: DummyModel, optimizer: torch.optim.Optimizer):
        self.model = model
        self.optimizer = optimizer
        self.global_step = 0

class DummyTrainingBridge:
    def build_trainable_model(self, source: ModelSourceRef, cfg: dict) -> DummyTrainableHandle:
        model = DummyModel()
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        return DummyTrainableHandle(model, opt)

    def forward_for_supervised_loss(self, model: DummyTrainableHandle, batch: dict) -> LossParts:
        state = torch.as_tensor(batch["state"], dtype=torch.float32)
        target = torch.as_tensor(batch["action"], dtype=torch.float32)
        pred = model.model(state)
        loss_tensor = nn.functional.mse_loss(pred, target)
        return LossParts(
            total=loss_tensor.item(),
            by_task={},
            extras={"tensor": loss_tensor},
        )

    def optimizer_step(self, model: DummyTrainableHandle, loss: LossParts) -> TrainStepOutput:
        tensor_loss = loss.extras.get("tensor")
        if tensor_loss is not None and isinstance(tensor_loss, torch.Tensor):
            tensor_loss.backward()
            model.optimizer.step()
            model.optimizer.zero_grad()
            model.global_step += 1
        return TrainStepOutput(
            loss_total=loss.total, loss_by_task=loss.by_task,
            loss_by_source={}, global_step=model.global_step
        )

    def trainable_parameter_groups(self, cfg: dict) -> list[ParameterGroup]:
        return []
