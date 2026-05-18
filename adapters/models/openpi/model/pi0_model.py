from __future__ import annotations

from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

from adapters.models.openpi.model.config import Pi0AdapterConfig


def build_pi0_torch(cfg: Pi0AdapterConfig) -> PI0Pytorch:
    """Instantiate a PI0Pytorch model from a Pi0AdapterConfig.

    PI0Pytorch.__init__ only reads the following fields from its config arg:
        pi05, paligemma_variant, action_expert_variant, action_dim,
        action_horizon, dtype, pytorch_compile_mode
    Pi0AdapterConfig has exactly these fields, so it can be passed directly.

    Does NOT load any weights — weight loading is handled by OpenPITrainingBridge
    or OpenPICheckpointCodec.
    """
    return PI0Pytorch(cfg)
