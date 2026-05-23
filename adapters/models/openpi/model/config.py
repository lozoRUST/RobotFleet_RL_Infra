from __future__ import annotations
import dataclasses


@dataclasses.dataclass
class Pi0AdapterConfig:
    """Pure-Python config for the PI0Pytorch model.

    Field names match what PI0Pytorch.__init__ reads from config so that
    this object can be passed directly to PI0Pytorch(config).
    """
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    action_dim: int = 32
    action_horizon: int = 50
    proprio_dim: int = 8
    max_token_len: int = 48
    dtype: str = "bfloat16"
    pi05: bool = False
    # None disables torch.compile (required during training for gradient flow)
    pytorch_compile_mode: str | None = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)
