import os
import pytest
import torch
import torch.nn as nn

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
        artifact_format="state_dict", checksum="abc",
        model_family="dummy_vla", extras={}
    )
    report = codec.verify_compatibility(
        bad_artifact,
        OpenPIActionCodec().action_spec(),
        OpenPIObservationCodec().observation_spec(),
    )
    assert report.compatible is False
    assert len(report.issues) > 0
