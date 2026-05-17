from __future__ import annotations
from typing import Any
from core.contracts.model_source_adapter import ModelSourceAdapter, ModelSourceRef
from core.schemas.specs import ModelCapability

class DummySourceAdapter:
    name = "dummy_vla_source"
    family = "dummy_vla"

    def resolve_source(self, cfg: dict) -> ModelSourceRef:
        return ModelSourceRef(
            family="dummy_vla",
            uri=cfg.get("checkpoint_uri", "/tmp/dummy"),
            config_name="dummy",
            repo_ref="none",
            extras={}
        )

    def inspect_capabilities(self, source: ModelSourceRef) -> ModelCapability:
        return ModelCapability(
            supports_action_chunks=True,
            supports_continuous_actions=True,
            supports_discrete_action_tokens=False,
            supports_logprob=False,
            supports_value_head=False,
            supports_supervised_loss=True,
            supports_diffusion_or_flow_loss=False,
            supports_lora_export=False,
            supports_partial_weight_export=False,
            framework="torch",
        )

    def load_official_config(self, cfg: dict) -> Any:
        return {}

    def validate_source_version(self, source: ModelSourceRef) -> None:
        pass  # dummy always valid
