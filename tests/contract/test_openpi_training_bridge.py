"""Contract tests for OpenPITrainingBridge.

All tests use a mocked PI0Pytorch so no GPU or pretrained weights needed.
"""
from __future__ import annotations
import dataclasses
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from core.contracts.model_source_adapter import ModelSourceRef
from core.contracts.training_bridge import TrainableHandle, TrainStepOutput
from adapters.models.openpi.source_adapter import OpenPISourceAdapter


def _make_source() -> ModelSourceRef:
    adapter = OpenPISourceAdapter()
    return adapter.resolve_source(
        {"official_config_name": "pi0_libero", "checkpoint_uri": "/tmp", "backend": "torch"}
    )


def _make_batch(batch_size: int = 2, action_dim: int = 7, action_horizon: int = 4) -> dict:
    return {
        "observation/image": np.zeros((batch_size, 224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((batch_size, 224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros((batch_size, action_dim), dtype=np.float32),
        "prompt": ["pick up block"] * batch_size,
        "action": np.zeros((batch_size, action_horizon, action_dim), dtype=np.float32),
    }


class _TinyModel(nn.Module):
    """Minimal stub that mimics PI0Pytorch's forward/sample_actions interface."""
    def __init__(self, action_horizon=4, action_dim=7):
        super().__init__()
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.linear = nn.Linear(1, 1)  # needs at least one param for optimizer

    def forward(self, observation, actions, noise=None, time=None):
        B = actions.shape[0]
        return torch.zeros(B, self.action_horizon, self.action_dim, requires_grad=True)

    def sample_actions(self, device, observation, noise=None, num_steps=10):
        B = observation.state.shape[0]
        return torch.zeros(B, self.action_horizon, self.action_dim)


def _make_bridge_with_tiny_model(action_dim=7, action_horizon=4):
    """Return an OpenPITrainingBridge whose build_trainable_model uses _TinyModel."""
    from adapters.models.openpi.training_bridge import OpenPITrainingBridge
    from adapters.models.openpi.model.config import Pi0AdapterConfig

    bridge = OpenPITrainingBridge()
    source = _make_source()
    cfg = {
        "model_config": Pi0AdapterConfig(
            action_dim=action_dim,
            action_horizon=action_horizon,
            pytorch_compile_mode=None,
        ).to_dict(),
        "lr": 1e-4,
    }
    with patch(
        "adapters.models.openpi.training_bridge.build_pi0_torch",
        return_value=_TinyModel(action_horizon=action_horizon, action_dim=action_dim),
    ):
        handle = bridge.build_trainable_model(source, cfg)

    # Avoid downloading tokenizer in tests
    def _mock_tokenize(prompts, device):
        B = len(prompts)
        return (
            torch.zeros(B, 48, dtype=torch.long),
            torch.ones(B, 48, dtype=torch.bool),
        )
    bridge._tokenize = _mock_tokenize
    return bridge, handle


def test_build_trainable_model_returns_handle():
    bridge, handle = _make_bridge_with_tiny_model()
    assert isinstance(handle, TrainableHandle)
    assert hasattr(handle, "model")
    assert hasattr(handle, "optimizer")
    assert handle.global_step == 0


def test_forward_for_supervised_loss_returns_loss_parts():
    from core.contracts.algorithm_plugin import LossParts
    bridge, handle = _make_bridge_with_tiny_model(action_dim=7, action_horizon=4)
    batch = _make_batch(batch_size=2, action_dim=7, action_horizon=4)
    loss = bridge.forward_for_supervised_loss(handle, batch)
    assert isinstance(loss, LossParts)
    assert isinstance(loss.total, float)
    assert "tensor" in loss.extras
    assert isinstance(loss.extras["tensor"], torch.Tensor)


def test_optimizer_step_increments_global_step():
    bridge, handle = _make_bridge_with_tiny_model(action_dim=7, action_horizon=4)
    batch = _make_batch(batch_size=2, action_dim=7, action_horizon=4)
    loss = bridge.forward_for_supervised_loss(handle, batch)
    out = bridge.optimizer_step(handle, loss)
    assert isinstance(out, TrainStepOutput)
    assert out.global_step == 1
    assert handle.global_step == 1


def test_trainable_parameter_groups_returns_list():
    bridge, handle = _make_bridge_with_tiny_model()
    groups = bridge.trainable_parameter_groups({"freeze_vlm": False})
    assert isinstance(groups, list)


def test_forward_then_step_does_not_raise():
    bridge, handle = _make_bridge_with_tiny_model(action_dim=7, action_horizon=4)
    batch = _make_batch(batch_size=2, action_dim=7, action_horizon=4)
    loss = bridge.forward_for_supervised_loss(handle, batch)
    bridge.optimizer_step(handle, loss)  # must not raise
