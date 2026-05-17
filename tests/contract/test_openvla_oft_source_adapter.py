import pytest
from unittest.mock import MagicMock, patch
from adapters.models.openvla_oft.source_adapter import OpenVLAOFTSourceAdapter, OpenVLAOFTHandle
from core.schemas.specs import ModelCapability
from core.contracts.training_bridge import TrainableHandle

def test_resolve_source_stores_config():
    adapter = OpenVLAOFTSourceAdapter()
    cfg = {
        "vla_path": "openvla/openvla-7b",
        "pretrained_checkpoint": "/tmp/ckpt",
        "use_l1_regression": True,
        "use_diffusion": False,
        "use_film": False,
        "num_images_in_input": 1,
        "use_proprio": True,
        "lora_rank": 32,
        "unnorm_key": "libero_spatial",
    }
    source = adapter.resolve_source(cfg)
    assert source.family == "openvla_oft"
    assert source.extras["vla_path"] == "openvla/openvla-7b"
    assert source.extras["lora_rank"] == 32

def test_inspect_capabilities_torch():
    adapter = OpenVLAOFTSourceAdapter()
    cfg = {"vla_path": "openvla/openvla-7b", "pretrained_checkpoint": "/tmp", "use_l1_regression": True,
           "use_diffusion": False, "use_film": False, "num_images_in_input": 1, "use_proprio": True,
           "lora_rank": 32, "unnorm_key": "libero"}
    source = adapter.resolve_source(cfg)
    cap = adapter.inspect_capabilities(source)
    assert isinstance(cap, ModelCapability)
    assert cap.framework == "torch"
    assert cap.supports_action_chunks is True
    assert cap.supports_lora_export is True

def test_load_official_config_returns_dict():
    adapter = OpenVLAOFTSourceAdapter()
    cfg = {"vla_path": "openvla/openvla-7b", "pretrained_checkpoint": "/tmp"}
    result = adapter.load_official_config(cfg)
    assert isinstance(result, dict)
    assert "vla_path" in result

def test_validate_source_version_passes():
    adapter = OpenVLAOFTSourceAdapter()
    cfg = {"vla_path": "openvla/openvla-7b", "pretrained_checkpoint": "/tmp", "use_l1_regression": True,
           "use_diffusion": False, "use_film": False, "num_images_in_input": 1, "use_proprio": True,
           "lora_rank": 32, "unnorm_key": "libero"}
    source = adapter.resolve_source(cfg)
    adapter.validate_source_version(source)  # no lock → should pass

def test_openvla_oft_handle_is_trainable_handle():
    import torch.nn as nn
    mock_model = MagicMock(spec=nn.Module)
    handle = OpenVLAOFTHandle(
        vla=mock_model, processor=MagicMock(),
        action_head=MagicMock(), proprio_projector=None,
        global_step=0
    )
    assert isinstance(handle, TrainableHandle)
    assert handle.vla is mock_model

def test_build_trainable_model_calls_get_model(monkeypatch):
    """build_trainable_model lazily imports get_model and returns an OpenVLAOFTHandle."""
    import torch.nn as nn
    mock_vla = MagicMock(spec=nn.Module)
    mock_vla.llm_dim = 4096
    mock_action_head = MagicMock()
    mock_proprio = MagicMock()

    with patch("adapters.models.openvla_oft.source_adapter._get_model", return_value=mock_vla), \
         patch("adapters.models.openvla_oft.source_adapter._get_action_head", return_value=mock_action_head), \
         patch("adapters.models.openvla_oft.source_adapter._get_proprio_projector", return_value=mock_proprio):
        adapter = OpenVLAOFTSourceAdapter()
        cfg = {"vla_path": "openvla/openvla-7b", "pretrained_checkpoint": "/tmp", "use_l1_regression": True,
               "use_diffusion": False, "use_film": False, "num_images_in_input": 1, "use_proprio": True,
               "lora_rank": 32, "unnorm_key": "libero"}
        source = adapter.resolve_source(cfg)
        handle = adapter.build_trainable_model(source, {})
    assert isinstance(handle, OpenVLAOFTHandle)
