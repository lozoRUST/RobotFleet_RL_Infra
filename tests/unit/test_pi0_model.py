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
