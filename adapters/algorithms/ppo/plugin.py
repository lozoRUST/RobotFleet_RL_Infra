from __future__ import annotations
import math
from core.contracts.algorithm_plugin import LossParts, AlgorithmState
from core.schemas.specs import ModelCapability
from core.schemas.episode import EpisodeManifest
from core.contracts.training_bridge import TrainableHandle


class PPOPlugin:
    """
    Proximal Policy Optimization skeleton.
    compute_loss raises NotImplementedError until adapter provides compute_logprob and compute_v_values.
    """
    name = "ppo"

    def __init__(self, cfg: dict):
        self.clip_eps = cfg.get("clip_eps", 0.2)
        self.vf_coef = cfg.get("vf_coef", 0.5)
        self.ent_coef = cfg.get("ent_coef", 0.01)
        self.gae_lambda = cfg.get("gae_lambda", 0.95)
        self.discount = cfg.get("discount", 0.99)

    def required_sample_fields(self) -> set[str]:
        return {"obs", "actions", "rewards", "dones", "logprob", "value"}

    def required_model_capabilities(self) -> set[str]:
        return {"supports_on_policy_logprob", "supports_value_head"}

    def sampling_constraints(self) -> dict:
        return {
            "max_policy_lag_steps": 0,
            "require_next_obs": False,
        }

    def validate_capability(self, capability: ModelCapability) -> None:
        missing = []
        if not capability.supports_on_policy_logprob:
            missing.append("supports_on_policy_logprob")
        if not capability.supports_value_head:
            missing.append("supports_value_head")
        if missing:
            raise ValueError(
                f"PPO requires the following capabilities not provided by this adapter: "
                f"{missing}. Implement ValueBridge.compute_logprob and "
                f"compute_v_values in your model adapter before using PPO."
            )

    def initialize(self, trainable: TrainableHandle, cfg: dict) -> AlgorithmState:
        return AlgorithmState(step=0, extras={})

    def compute_loss(self, trainable: TrainableHandle, batch: dict,
                     state: AlgorithmState, value_bridge) -> LossParts:
        raise NotImplementedError(
            "PPO.compute_loss is not yet implemented. "
            "To implement: (1) ensure adapter provides ValueBridge.compute_logprob "
            "and compute_v_values; (2) implement GAE advantage estimation; "
            "(3) implement clipped surrogate objective L^CLIP + vf_coef * L^VF - ent_coef * S."
        )

    def on_episode_ingested(self, manifest: EpisodeManifest) -> dict:
        return {}
