from __future__ import annotations
import math
from core.contracts.algorithm_plugin import LossParts, AlgorithmState
from core.schemas.specs import ModelCapability
from core.schemas.episode import EpisodeManifest
from core.contracts.training_bridge import TrainableHandle


class GRPOPlugin:
    """
    Group Relative Policy Optimization skeleton.
    compute_loss raises NotImplementedError until adapter provides compute_logprob.
    """
    name = "grpo"

    def __init__(self, cfg: dict):
        self.group_size = cfg.get("group_size", 8)
        self.clip_eps = cfg.get("clip_eps", 0.2)
        self.discount = cfg.get("discount", 0.99)

    def required_sample_fields(self) -> set[str]:
        return {"obs", "actions", "group_rewards", "old_logprob"}

    def required_model_capabilities(self) -> set[str]:
        return {"supports_on_policy_logprob"}

    def sampling_constraints(self) -> dict:
        return {
            "max_policy_lag_steps": 0,
            "group_size": self.group_size,
        }

    def validate_capability(self, capability: ModelCapability) -> None:
        if not capability.supports_on_policy_logprob:
            raise ValueError(
                "GRPO requires supports_on_policy_logprob=True. "
                "Implement ValueBridge.compute_logprob in your model adapter."
            )

    def initialize(self, trainable: TrainableHandle, cfg: dict) -> AlgorithmState:
        return AlgorithmState(step=0, extras={"group_size": self.group_size})

    def compute_loss(self, trainable: TrainableHandle, batch: dict,
                     state: AlgorithmState, value_bridge) -> LossParts:
        raise NotImplementedError(
            "GRPO.compute_loss is not yet implemented. "
            "To implement: (1) ensure adapter provides ValueBridge.compute_logprob; "
            "(2) compute normalized group rewards: A_i = (r_i - mean) / (std + eps); "
            "(3) compute clipped ratio: ρ = π(a|s) / π_old(a|s); "
            "(4) loss = -mean(clip(ρ, 1-ε, 1+ε) * A)."
        )

    def on_episode_ingested(self, manifest: EpisodeManifest) -> dict:
        return {}
