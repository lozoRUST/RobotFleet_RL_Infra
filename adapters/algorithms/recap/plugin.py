from __future__ import annotations
import numpy as np
import torch
from core.contracts.algorithm_plugin import LossParts, AlgorithmState
from core.schemas.specs import ModelCapability
from core.schemas.episode import EpisodeManifest
from core.contracts.training_bridge import TrainableHandle


class RECAPPlugin:
    """
    RECAP-style online RL plugin.

    Loss = reward_weighted_BC_loss
         = weighted sum where w_i = softmax(temperature * (r_i + success_bonus * success_i))
    Approximated via weighted MSE when exact logprob unavailable.
    """
    name = "recap"

    def __init__(self, cfg: dict):
        self.temperature = cfg.get("reward_weight_temperature", 1.0)
        self.success_bonus = cfg.get("success_bonus", 1.0)
        self.max_policy_lag = cfg.get("max_policy_lag_steps", 2000)

    def required_sample_fields(self) -> set[str]:
        return {"obs", "actions", "reward", "success_signal"}

    def required_model_capabilities(self) -> set[str]:
        return {"supports_supervised_loss"}

    def sampling_constraints(self) -> dict:
        return {
            "max_policy_lag_steps": self.max_policy_lag,
            "require_next_obs": False,
            "filter_intervention_frames": False,
        }

    def validate_capability(self, capability: ModelCapability) -> None:
        if not capability.supports_supervised_loss:
            raise ValueError(
                "RECAP requires supports_supervised_loss=True. "
                "Implement TrainingBridge.forward_for_supervised_loss."
            )

    def initialize(self, trainable: TrainableHandle, cfg: dict) -> AlgorithmState:
        return AlgorithmState(step=0, extras={})

    def compute_loss(self, trainable: TrainableHandle, batch: dict,
                     state: AlgorithmState, training_bridge) -> LossParts:
        rewards = np.array(batch["reward"], dtype=np.float32)
        success = np.array(batch["success_signal"], dtype=np.float32)
        combined = rewards + self.success_bonus * success

        combined_t = torch.tensor(combined)
        weights = torch.softmax(self.temperature * combined_t, dim=0)

        base_loss = training_bridge.forward_for_supervised_loss(trainable, batch)
        tensor = base_loss.extras.get("tensor")
        if tensor is not None and isinstance(tensor, torch.Tensor):
            weighted_loss = (weights * tensor).sum() if tensor.dim() > 0 else weights.mean() * tensor
        else:
            weighted_loss = torch.tensor(base_loss.total * weights.mean().item())

        if isinstance(weighted_loss, torch.Tensor) and weighted_loss.requires_grad:
            trainable.optimizer.zero_grad(set_to_none=True)
            weighted_loss.backward()
            trainable.optimizer.step()
            trainable.global_step += 1

        state.step += 1
        wl = weighted_loss.item() if isinstance(weighted_loss, torch.Tensor) else float(weighted_loss)
        return LossParts(
            total=wl,
            by_task={},
            extras={
                "reward_weighted_bc_loss": wl,
                "mean_reward": float(rewards.mean()),
                "success_rate": float(success.mean()),
            }
        )

    def on_episode_ingested(self, manifest: EpisodeManifest) -> dict:
        return {"success": manifest.success}
