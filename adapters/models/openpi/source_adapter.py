from __future__ import annotations
from typing import Any
from core.contracts.model_source_adapter import ModelSourceRef
from core.schemas.specs import ModelCapability


class OpenPISourceAdapter:
    """Source adapter for OpenPI (pi0) VLA models.

    Does NOT eagerly load the model — model loading is deferred to TrainingBridge.
    Stores config references in ModelSourceRef.extras for later use.
    """
    name = "openpi_source"
    family = "openpi"

    def resolve_source(self, cfg: dict) -> ModelSourceRef:
        return ModelSourceRef(
            family="openpi",
            uri=cfg.get("checkpoint_uri", ""),
            config_name=cfg.get("official_config_name", ""),
            repo_ref=cfg.get("backend", "torch"),
            extras={
                "official_config_name": cfg.get("official_config_name", ""),
                "checkpoint_uri": cfg.get("checkpoint_uri", ""),
                "asset_id": cfg.get("asset_id"),
                "backend": cfg.get("backend", "torch"),
                "expected_git_sha": cfg.get("expected_git_sha"),
            },
        )

    def inspect_capabilities(self, source: ModelSourceRef) -> ModelCapability:
        return ModelCapability(
            supports_action_chunks=True,
            supports_continuous_actions=True,
            supports_discrete_action_tokens=False,
            supports_logprob=False,
            supports_value_head=False,
            supports_supervised_loss=True,
            supports_diffusion_or_flow_loss=True,
            supports_lora_export=False,
            supports_partial_weight_export=False,
            framework="torch",
        )

    def load_official_config(self, cfg: dict) -> dict:
        """Return config dict. Actual TrainConfig construction is deferred to TrainingBridge."""
        return {
            "official_config_name": cfg.get("official_config_name", ""),
            "checkpoint_uri": cfg.get("checkpoint_uri", ""),
            "asset_id": cfg.get("asset_id"),
            "backend": cfg.get("backend", "torch"),
        }

    def validate_source_version(self, source: ModelSourceRef) -> None:
        """Check git SHA or container digest if an expected value is recorded."""
        expected = source.extras.get("expected_git_sha")
        if expected is None:
            return
        actual = source.extras.get("actual_git_sha")
        if actual is not None and actual != expected:
            raise ValueError(
                f"OpenPI source version mismatch: expected git sha '{expected}', "
                f"got '{actual}'"
            )
