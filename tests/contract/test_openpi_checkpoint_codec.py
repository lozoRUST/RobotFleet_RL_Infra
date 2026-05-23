import os
import pytest
import torch
import torch.nn as nn
from unittest.mock import patch

from adapters.models.openpi.checkpoint_codec import (
    OpenPICheckpointCodec,
    OpenPITrainableHandle,
)
from adapters.models.openpi.observation_codec import OpenPIObservationCodec
from adapters.models.openpi.action_codec import OpenPIActionCodec
from core.schemas.checkpoint import CheckpointArtifact


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)


def _make_handle():
    model = _TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    return OpenPITrainableHandle(model=model, optimizer=optimizer, global_step=5)


def test_export_creates_pt_file(tmp_path):
    codec = OpenPICheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(handle, {"checkpoint_store_uri": str(tmp_path)})
    assert artifact.model_family == "openpi"
    assert artifact.artifact_uri.endswith(".pt")
    assert os.path.isfile(artifact.artifact_uri)


def test_export_stores_global_step(tmp_path):
    codec = OpenPICheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(handle, {"checkpoint_store_uri": str(tmp_path)})
    assert artifact.extras["global_step"] == 5


def test_export_stores_spec_hashes(tmp_path):
    codec = OpenPICheckpointCodec()
    handle = _make_handle()
    cfg = {
        "checkpoint_store_uri": str(tmp_path),
        "observation_spec_hash": "obs_hash_abc",
        "action_spec_hash": "act_hash_def",
    }
    artifact = codec.export_for_actor(handle, cfg)
    assert artifact.extras["observation_spec_hash"] == "obs_hash_abc"
    assert artifact.extras["action_spec_hash"] == "act_hash_def"


def test_export_artifact_format_is_full_weights(tmp_path):
    codec = OpenPICheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(handle, {"checkpoint_store_uri": str(tmp_path)})
    assert artifact.artifact_format == "full_weights"


def test_import_roundtrip(tmp_path):
    codec = OpenPICheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(handle, {"checkpoint_store_uri": str(tmp_path)})

    new_handle = _make_handle()
    from adapters.models.openpi.source_adapter import OpenPISourceAdapter
    source = OpenPISourceAdapter().resolve_source(
        {"official_config_name": "pi0_libero", "checkpoint_uri": "/tmp", "asset_id": None}
    )
    restored = codec.import_for_training(artifact, source, target_model=new_handle.model)
    assert isinstance(restored, OpenPITrainableHandle)
    orig_w = handle.model.linear.weight
    rest_w = restored.model.linear.weight
    assert torch.allclose(orig_w, rest_w)


def test_import_without_target_model_raises(tmp_path):
    """import_for_training without target_model should raise ValueError."""
    codec = OpenPICheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(handle, {"checkpoint_store_uri": str(tmp_path)})

    from adapters.models.openpi.source_adapter import OpenPISourceAdapter
    source = OpenPISourceAdapter().resolve_source(
        {"official_config_name": "pi0_libero", "checkpoint_uri": "/tmp", "asset_id": None}
    )
    with pytest.raises(ValueError, match="target_model is required"):
        codec.import_for_training(artifact, source, target_model=None)


def test_load_for_actor_runtime_returns_module(tmp_path):
    """load_for_actor_runtime should load a checkpoint and return an nn.Module."""
    codec = OpenPICheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(handle, {"checkpoint_store_uri": str(tmp_path)})

    # Mock build_pi0_torch to return a _TinyModel (avoids heavy PI0Pytorch).
    # The import happens inside load_for_actor_runtime's body, so we patch
    # at the source module.
    with patch(
        "adapters.models.openpi.model.pi0_model.build_pi0_torch",
        return_value=_TinyModel(),
    ):
        model = codec.load_for_actor_runtime(artifact, runtime_cfg={})

    assert isinstance(model, nn.Module)
    # Model should be in eval mode
    assert not model.training
    # Weights should match the exported handle
    orig_w = handle.model.linear.weight.detach()
    loaded_w = model.linear.weight.detach()
    assert torch.allclose(orig_w, loaded_w)


def test_verify_compatibility_correct_family(tmp_path):
    codec = OpenPICheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(handle, {"checkpoint_store_uri": str(tmp_path)})
    report = codec.verify_compatibility(
        artifact,
        OpenPIActionCodec().action_spec(),
        OpenPIObservationCodec().observation_spec(),
    )
    assert report.compatible is True
    assert report.issues == []


def test_verify_compatibility_wrong_family(tmp_path):
    codec = OpenPICheckpointCodec()
    bad_artifact = CheckpointArtifact(
        checkpoint_id="x", artifact_uri="/tmp/x.pt",
        artifact_format="full_weights", checksum="abc",
        model_family="dummy_vla", extras={}
    )
    report = codec.verify_compatibility(
        bad_artifact,
        OpenPIActionCodec().action_spec(),
        OpenPIObservationCodec().observation_spec(),
    )
    assert report.compatible is False
    assert len(report.issues) > 0
