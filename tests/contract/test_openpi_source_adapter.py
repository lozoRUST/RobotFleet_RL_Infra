from unittest.mock import MagicMock, patch
import pytest
from adapters.models.openpi.source_adapter import OpenPISourceAdapter
from core.schemas.specs import ModelCapability


def test_resolve_source_stores_config():
    adapter = OpenPISourceAdapter()
    cfg = {
        "official_config_name": "pi0_libero",
        "checkpoint_uri": "/tmp/pi0_ckpt",
        "asset_id": "libero_norm_stats",
        "backend": "jax",
    }
    source = adapter.resolve_source(cfg)
    assert source.family == "openpi"
    assert source.uri == "/tmp/pi0_ckpt"
    assert source.extras["official_config_name"] == "pi0_libero"


def test_inspect_capabilities_torch():
    adapter = OpenPISourceAdapter()
    cfg = {"official_config_name": "pi0_libero", "checkpoint_uri": "/tmp", "asset_id": None, "backend": "torch"}
    source = adapter.resolve_source(cfg)
    cap = adapter.inspect_capabilities(source)
    assert isinstance(cap, ModelCapability)
    assert cap.framework == "torch"
    assert cap.supports_action_chunks is True
    assert cap.supports_supervised_loss is True


def test_load_official_config_returns_dict():
    adapter = OpenPISourceAdapter()
    cfg = {"official_config_name": "pi0_libero", "checkpoint_uri": "/tmp", "asset_id": None, "backend": "jax"}
    result = adapter.load_official_config(cfg)
    assert isinstance(result, dict)
    assert "official_config_name" in result


def test_validate_source_version_no_lock_passes():
    adapter = OpenPISourceAdapter()
    cfg = {"official_config_name": "pi0_libero", "checkpoint_uri": "/tmp", "asset_id": None, "backend": "jax"}
    source = adapter.resolve_source(cfg)
    # No lock in cfg → should pass silently
    adapter.validate_source_version(source)


def test_validate_source_version_mismatch_raises():
    adapter = OpenPISourceAdapter()
    cfg = {
        "official_config_name": "pi0_libero", "checkpoint_uri": "/tmp",
        "asset_id": None, "backend": "jax",
        "expected_git_sha": "abc123",
    }
    source = adapter.resolve_source(cfg)
    # Inject a different actual sha into extras
    source.extras["actual_git_sha"] = "deadbeef"
    with pytest.raises(ValueError, match="version"):
        adapter.validate_source_version(source)
