from __future__ import annotations
import math
import numpy as np
import torch
from core.contracts.algorithm_plugin import LossParts, AlgorithmState
from core.schemas.specs import ModelCapability
from core.schemas.episode import EpisodeManifest
from core.contracts.training_bridge import TrainableHandle


class StubValueBridge:
    """Minimal stub for unit-testing IQL loss shape without a real VLA adapter."""
    def compute_q_values(self, model, obs, actions):
        B = actions.shape[0] if hasattr(actions, "shape") else len(actions)
        return torch.zeros(B, requires_grad=True)

    def compute_v_values(self, model, obs):
        B = obs["state"].shape[0] if isinstance(obs, dict) else 1
        return torch.zeros(B, requires_grad=True)

    def compute_logprob(self, model, obs, actions):
        B = actions.shape[0] if hasattr(actions, "shape") else 1
        return torch.zeros(B, requires_grad=True)

    def forward_for_supervised_loss(self, model, batch):
        return LossParts(total=0.0, by_task={}, extras={"tensor": torch.tensor(0.0, requires_grad=True)})


def _expectile_loss(diff: torch.Tensor, expectile: float) -> torch.Tensor:
    """Asymmetric L2 loss for IQL V-function: τ * max(d,0)^2 + (1-τ) * min(d,0)^2."""
    weight = torch.where(diff >= 0,
                         torch.full_like(diff, expectile),
                         torch.full_like(diff, 1.0 - expectile))
    return (weight * diff.pow(2)).mean()


class IQLPlugin:
    """
    Implicit Q-Learning (Kostrikov et al. 2021).
    Loss = V-loss (expectile) + Q-loss (Bellman TD) + actor-loss (advantage-weighted BC).
    Required: supports_q_value_head=True, supports_iql_value_decomposition=True
    """
    name = "iql"

    def __init__(self, cfg: dict):
        self.expectile = cfg.get("expectile", 0.7)
        self.temperature = cfg.get("temperature", 3.0)
        self.discount = cfg.get("discount", 0.99)
        self.n_step = cfg.get("n_step", 1)

    def required_sample_fields(self) -> set[str]:
        return {"obs", "actions", "rewards", "next_obs", "dones", "discounts"}

    def required_model_capabilities(self) -> set[str]:
        return {"supports_q_value_head", "supports_iql_value_decomposition", "supports_supervised_loss"}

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
                "IQL requires supports_q_value_head=True. "
                "Implement ValueBridge.compute_q_values in your model adapter."
            )
        if not capability.supports_iql_value_decomposition:
            raise ValueError(
                "IQL requires supports_iql_value_decomposition=True. "
                "Implement ValueBridge.compute_v_values in your model adapter."
            )

    def initialize(self, trainable: TrainableHandle, cfg: dict) -> AlgorithmState:
        return AlgorithmState(step=0, extras={})

    def compute_loss(self, trainable: TrainableHandle, batch: dict,
                     state: AlgorithmState, value_bridge) -> LossParts:
        obs = batch["obs"]
        next_obs = batch["next_obs"]
        actions = torch.tensor(np.array(batch["actions"]), dtype=torch.float32)
        rewards = torch.tensor(np.array(batch["rewards"]), dtype=torch.float32)
        dones = torch.tensor(np.array(batch["dones"]), dtype=torch.float32)
        discounts = torch.tensor(np.array(batch["discounts"]), dtype=torch.float32)

        q_sa = value_bridge.compute_q_values(trainable, obs, actions)
        v_s = value_bridge.compute_v_values(trainable, obs)
        v_next = value_bridge.compute_v_values(trainable, next_obs)

        # V-loss (expectile)
        v_loss = _expectile_loss(q_sa.detach() - v_s, self.expectile)

        # Q-loss (Bellman)
        td_target = rewards + discounts * (1.0 - dones) * v_next.detach()
        q_loss = ((q_sa - td_target) ** 2).mean()

        # Actor-loss: advantage-weighted BC
        advantage = (q_sa - v_s).detach()
        weights = torch.exp(self.temperature * advantage).clamp(max=100.0)
        bc_loss_parts = value_bridge.forward_for_supervised_loss(trainable, batch)
        bc_tensor = bc_loss_parts.extras.get("tensor", torch.tensor(bc_loss_parts.total))
        actor_loss = (weights * bc_tensor).mean() if bc_tensor.dim() > 0 else weights.mean() * bc_tensor

        total = v_loss + q_loss + actor_loss
        state.step += 1
        return LossParts(
            total=total.item(),
            by_task={},
            extras={"v_loss": v_loss.item(), "q_loss": q_loss.item(),
                    "actor_loss": actor_loss.item(), "tensor": total}
        )

    def on_episode_ingested(self, manifest: EpisodeManifest) -> dict:
        return {}
