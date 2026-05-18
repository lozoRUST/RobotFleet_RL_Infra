import pytest
from adapters.models.openpi.model.config import Pi0AdapterConfig


def test_default_config_fields():
    cfg = Pi0AdapterConfig()
    assert cfg.paligemma_variant == "gemma_2b"
    assert cfg.action_expert_variant == "gemma_300m"
    assert cfg.action_dim == 32
    assert cfg.action_horizon == 16
    assert cfg.max_token_len == 48
    assert cfg.dtype == "bfloat16"
    assert cfg.pi05 is False
    assert cfg.pytorch_compile_mode is None


def test_override_fields():
    cfg = Pi0AdapterConfig(action_dim=7, action_horizon=8, dtype="float32")
    assert cfg.action_dim == 7
    assert cfg.action_horizon == 8
    assert cfg.dtype == "float32"


def test_from_dict():
    d = {"action_dim": 7, "action_horizon": 8}
    cfg = Pi0AdapterConfig(**d)
    assert cfg.action_dim == 7
    assert cfg.action_horizon == 8


def test_to_dict():
    cfg = Pi0AdapterConfig()
    d = cfg.to_dict()
    assert d["paligemma_variant"] == "gemma_2b"
    assert d["action_dim"] == 32


from unittest.mock import patch, MagicMock
import torch.nn as nn


def test_build_pi0_torch_returns_nn_module():
    """build_pi0_torch should return a torch.nn.Module without loading real weights."""
    from adapters.models.openpi.model.pi0_model import build_pi0_torch

    cfg = Pi0AdapterConfig(
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
    )
    mock_model = MagicMock(spec=nn.Module)
    with patch(
        "adapters.models.openpi.model.pi0_model.PI0Pytorch",
        return_value=mock_model,
    ) as mock_cls:
        model = build_pi0_torch(cfg)
        mock_cls.assert_called_once_with(cfg)
        assert model is mock_model


def test_build_pi0_torch_passes_config_object():
    from adapters.models.openpi.model.pi0_model import build_pi0_torch

    cfg = Pi0AdapterConfig(action_dim=7, action_horizon=8)
    with patch("adapters.models.openpi.model.pi0_model.PI0Pytorch") as mock_cls:
        mock_cls.return_value = MagicMock(spec=nn.Module)
        build_pi0_torch(cfg)
        call_args = mock_cls.call_args[0]
        passed_cfg = call_args[0]
        assert passed_cfg.action_dim == 7
        assert passed_cfg.action_horizon == 8
