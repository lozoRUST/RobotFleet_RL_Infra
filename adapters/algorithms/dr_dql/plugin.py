from __future__ import annotations
import math
import numpy as np
import torch
from core.contracts.algorithm_plugin import LossParts, AlgorithmState
from core.schemas.specs import ModelCapability
from core.schemas.episode import EpisodeManifest
from core.contracts.training_bridge import TrainableHandle


class StubDRValueBridge:
    """Stub for unit testing DR-DQL loss shape."""
    def __init__(self, num_quantiles: int = 8):
        self.num_quantiles = num_quantiles

    def compute_q_values(self, model, obs, actions):
        B = actions.shape[0]
        return torch.zeros(B, requires_grad=True)

    def compute_distributional_q(self, model, obs, actions):
        B = actions.shape[0]
        return torch.zeros(B, self.num_quantiles, requires_grad=True)

    def forward_for_supervised_loss(self, model, batch):
        return LossParts(total=0.0, by_task={}, extras={"tensor": torch.tensor(0.0, requires_grad=True)})


def _quantile_huber_loss(
    pred_quantiles: torch.Tensor,  # (B, N)
    target: torch.Tensor,          # (B,)
    kappa: float = 1.0
) -> torch.Tensor:
    """QR-DQN quantile Huber loss."""
    N = pred_quantiles.shape[1]
    taus = (torch.arange(N, dtype=torch.float32) + 0.5) / N
    if target.dim() == 1:
        target = target.unsqueeze(1)  # (B, 1)
    pred = pred_quantiles.unsqueeze(2)   # (B, N, 1)
    tgt = target.unsqueeze(1)            # (B, 1, 1)
    diff = tgt - pred                    # (B, N, 1)
    huber = torch.where(diff.abs() <= kappa,
                        0.5 * diff.pow(2),
                        kappa * (diff.abs() - 0.5 * kappa))
    taus_bc = taus.view(1, N, 1)
    return (torch.abs(taus_bc - (diff < 0).float()) * huber).mean()


class DRDQLPlugin:
    """
    Distributional Regularized Deep Q-Learning.
    Loss = distributional_q_loss + bc_reg_weight * bc_regularization_loss
    supports_distributional_value optional (falls back to MSE Q-loss if False).
    """
    name = "dr_dql"

    def __init__(self, cfg: dict):
        self.bc_reg_weight = cfg.get("bc_reg_weight", 0.1)
        self.discount = cfg.get("discount", 0.99)
        self.num_quantiles = cfg.get("num_quantiles", 8)
        self.n_step = cfg.get("n_step", 1)
        self._use_distributional: bool | None = None

    def required_sample_fields(self) -> set[str]:
        return {"obs", "actions", "rewards", "next_obs", "dones", "discounts"}

    def required_model_capabilities(self) -> set[str]:
        return {"supports_q_value_head", "supports_supervised_loss"}

    def sampling_constraints(self) -> dict:
        return {
            "max_policy_lag_steps": math.inf,
            "require_next_obs": True,
            "filter_intervention_frames": False,
            "n_step": self.n_step,
            "discount": self.discount,
        }

    def validate_capability(self, capability: ModelCapability) -> None:
        if not capability.supports_q_value_head:
            raise ValueError(
                "DR-DQL requires supports_q_value_head=True. "
                "Implement ValueBridge.compute_q_values in your model adapter."
            )
        if not capability.supports_supervised_loss:
            raise ValueError(
                "DR-DQL requires supports_supervised_loss=True for BC regularization. "
                "Implement TrainingBridge.forward_for_supervised_loss in your adapter."
            )
        self._use_distributional = capability.supports_distributional_value

    def initialize(self, trainable: TrainableHandle, cfg: dict) -> AlgorithmState:
        return AlgorithmState(step=0, extras={"use_distributional": self._use_distributional})

    def compute_loss(self, trainable: TrainableHandle, batch: dict,
                     state: AlgorithmState, value_bridge) -> LossParts:
        obs = batch["obs"]
        next_obs = batch["next_obs"]
        actions = torch.tensor(np.array(batch["actions"]), dtype=torch.float32)
        rewards = torch.tensor(np.array(batch["rewards"]), dtype=torch.float32)
        dones = torch.tensor(np.array(batch["dones"]), dtype=torch.float32)
        discounts = torch.tensor(np.array(batch["discounts"]), dtype=torch.float32)

        use_dist = state.extras.get("use_distributional", False)

        if use_dist:
            pred_quantiles = value_bridge.compute_distributional_q(trainable, obs, actions)
            with torch.no_grad():
                next_q = value_bridge.compute_q_values(trainable, next_obs, actions)
                td_target = rewards + discounts * (1.0 - dones) * next_q
            q_loss = _quantile_huber_loss(pred_quantiles, td_target)
        else:
            q_sa = value_bridge.compute_q_values(trainable, obs, actions)
            with torch.no_grad():
                next_q = value_bridge.compute_q_values(trainable, next_obs, actions)
                td_target = rewards + discounts * (1.0 - dones) * next_q
            q_loss = ((q_sa - td_target) ** 2).mean()

        bc_reg = value_bridge.forward_for_supervised_loss(trainable, batch)
        bc_reg_tensor = bc_reg.extras.get("tensor", torch.tensor(bc_reg.total))

        total = q_loss + self.bc_reg_weight * bc_reg_tensor
        state.step += 1
        return LossParts(
            total=total.item() if isinstance(total, torch.Tensor) else total,
            by_task={},
            extras={
                "q_loss": q_loss.item() if isinstance(q_loss, torch.Tensor) else q_loss,
                "bc_reg_loss": bc_reg.total,
                "use_distributional": use_dist,
                "tensor": total,
            }
        )

    def on_episode_ingested(self, manifest: EpisodeManifest) -> dict:
        return {}
