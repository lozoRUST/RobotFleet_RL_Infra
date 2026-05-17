from __future__ import annotations
from typing import Any
from core.contracts.model_source_adapter import ModelSourceRef
from core.contracts.training_bridge import TrainableHandle
from core.schemas.specs import ModelCapability


def _get_model(cfg: Any):
    """Lazy import of get_model to avoid dlimp dependency at import time."""
    from experiments.robot.robot_utils import get_model
    return get_model(cfg)


def _get_action_head(cfg: Any, llm_dim: int):
    """Lazy import of get_action_head."""
    from experiments.robot.openvla_utils import get_action_head
    return get_action_head(cfg, llm_dim)


def _get_proprio_projector(cfg: Any, llm_dim: int, proprio_dim: int):
    """Lazy import of get_proprio_projector."""
    from experiments.robot.openvla_utils import get_proprio_projector
    return get_proprio_projector(cfg, llm_dim, proprio_dim)


class OpenVLAOFTHandle(TrainableHandle):
    """Component bundle for OpenVLA-OFT: VLA + processor + action head + proprio projector."""

    def __init__(self, vla, processor, action_head, proprio_projector, global_step: int = 0):
        self.vla = vla
        self.processor = processor
        self.action_head = action_head
        self.proprio_projector = proprio_projector
        self.global_step = global_step


class OpenVLAOFTSourceAdapter:
    """Source adapter for OpenVLA-OFT fine-tuned VLA models.

    Uses lazy imports to avoid hard dependency on dlimp at import time.
    All model loading is deferred to build_trainable_model().
    """
    name = "openvla_oft_source"
    family = "openvla_oft"

    def resolve_source(self, cfg: dict) -> ModelSourceRef:
        return ModelSourceRef(
            family="openvla_oft",
            uri=cfg.get("pretrained_checkpoint", ""),
            config_name=cfg.get("vla_path", ""),
            repo_ref="torch",
            extras={
                "vla_path": cfg.get("vla_path", ""),
                "pretrained_checkpoint": cfg.get("pretrained_checkpoint", ""),
                "use_l1_regression": cfg.get("use_l1_regression", True),
                "use_diffusion": cfg.get("use_diffusion", False),
                "use_film": cfg.get("use_film", False),
                "num_images_in_input": cfg.get("num_images_in_input", 1),
                "use_proprio": cfg.get("use_proprio", True),
                "lora_rank": cfg.get("lora_rank", 32),
                "unnorm_key": cfg.get("unnorm_key", ""),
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
            supports_diffusion_or_flow_loss=source.extras.get("use_diffusion", False),
            supports_lora_export=True,
            supports_partial_weight_export=True,
            framework="torch",
        )

    def load_official_config(self, cfg: dict) -> dict:
        return {k: v for k, v in cfg.items()}

    def validate_source_version(self, source: ModelSourceRef) -> None:
        pass  # No version lock for M3

    def build_trainable_model(self, source: ModelSourceRef, cfg: dict) -> OpenVLAOFTHandle:
        """Build VLA component bundle. Lazily imports from experiments.robot.*"""
        extras = source.extras
        vla = _get_model(extras)
        llm_dim = getattr(vla, "llm_dim", 4096)
        action_head = _get_action_head(extras, llm_dim)
        proprio_projector = None
        if extras.get("use_proprio"):
            proprio_projector = _get_proprio_projector(
                extras, llm_dim, extras.get("proprio_dim", 8)
            )
        return OpenVLAOFTHandle(
            vla=vla,
            processor=None,
            action_head=action_head,
            proprio_projector=proprio_projector,
            global_step=0,
        )
