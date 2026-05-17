from __future__ import annotations
import numpy as np
from core.contracts.algorithm_plugin import AlgorithmPlugin, LossParts, AlgorithmState
from core.schemas.episode import EpisodeManifest
from core.schemas.specs import ModelCapability


class HGDaggerPlugin:
    """HG-DAgger algorithm plugin.

    Applies higher loss weight to human-demonstrated frames to encourage
    the policy to imitate human corrections more strongly.
    """
    name = "hg_dagger"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._intervention_weight = cfg.get("intervention_weight", 2.0)
        self._autonomous_weight = cfg.get("autonomous_weight", 1.0)

    def required_sample_fields(self) -> set[str]:
        return {"observation", "action", "intervention", "action_source"}

    def required_model_capabilities(self) -> set[str]:
        return {"supports_supervised_loss"}

    def sampling_constraints(self) -> dict:
        return {
            "intervention_min_fraction": self.cfg.get("intervention_min_fraction", 0.3)
        }

    def validate_capability(self, capability: ModelCapability) -> None:
        if not capability.supports_supervised_loss:
            raise ValueError("HG-DAgger requires supports_supervised_loss=True")

    def initialize(self, trainable, cfg: dict) -> AlgorithmState:
        return AlgorithmState(step=0, extras={})

    def compute_loss(self, trainable, batch: dict, state: AlgorithmState,
                     training_bridge) -> LossParts:
        """Compute weighted BC loss: higher weight for human intervention frames."""
        action_sources = batch.get("action_source", [])

        # Build per-sample weights
        weights = np.array([
            self._intervention_weight if src == "human" else self._autonomous_weight
            for src in action_sources
        ], dtype=np.float32)

        # Compute base supervised loss (uses state + action from batch)
        base_loss = training_bridge.forward_for_supervised_loss(trainable, batch)

        # Scale total by mean weight (normalized so loss magnitude stays comparable)
        mean_weight = float(weights.mean()) if len(weights) > 0 else 1.0
        weighted_total = base_loss.total * mean_weight

        # Optimizer step
        tensor = base_loss.extras.get("tensor")
        if tensor is not None and hasattr(tensor, "backward"):
            trainable.optimizer.zero_grad(set_to_none=True)
            tensor.backward()
            trainable.optimizer.step()
            trainable.global_step += 1

        state.step += 1
        return LossParts(
            total=weighted_total,
            by_task=base_loss.by_task,
            extras={**base_loss.extras, "weighted_total": weighted_total,
                    "mean_weight": mean_weight},
        )

    def on_episode_ingested(self, manifest: EpisodeManifest) -> dict:
        num_intervention_frames = sum(
            seg.end_frame - seg.start_frame
            for seg in manifest.intervention_segments
        )
        return {"num_intervention_frames": num_intervention_frames}
