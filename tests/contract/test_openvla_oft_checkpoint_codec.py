import os, pytest
from unittest.mock import MagicMock, patch
import torch
import torch.nn as nn
from adapters.models.openvla_oft.checkpoint_codec import OpenVLAOFTCheckpointCodec
from adapters.models.openvla_oft.source_adapter import OpenVLAOFTHandle
from adapters.models.openvla_oft.observation_codec import OpenVLAOFTObservationCodec
from adapters.models.openvla_oft.action_codec import OpenVLAOFTActionCodec

def _make_handle(tmp_path=None):
    """Create a handle with real simple torch models."""
    vla = nn.Linear(8, 8)
    action_head = nn.Linear(8, 7)
    proprio_projector = nn.Linear(8, 8)
    return OpenVLAOFTHandle(
        vla=vla, processor=MagicMock(),
        action_head=action_head, proprio_projector=proprio_projector,
        global_step=10
    )

def test_export_lora_adapter(tmp_path):
    codec = OpenVLAOFTCheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(
        handle,
        {"checkpoint_store_uri": str(tmp_path), "export_mode": "lora_adapter"}
    )
    assert artifact.model_family == "openvla_oft"
    assert artifact.artifact_format == "lora_adapter"
    assert os.path.exists(artifact.artifact_uri)

def test_export_component_bundle(tmp_path):
    codec = OpenVLAOFTCheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(
        handle,
        {"checkpoint_store_uri": str(tmp_path), "export_mode": "component_bundle"}
    )
    assert artifact.artifact_format == "component_bundle"
    assert os.path.exists(artifact.artifact_uri)

def test_export_full_weights(tmp_path):
    codec = OpenVLAOFTCheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(
        handle,
        {"checkpoint_store_uri": str(tmp_path), "export_mode": "full_weights"}
    )
    assert artifact.artifact_format == "full_weights"
    assert os.path.exists(artifact.artifact_uri)

def test_verify_compatibility_correct_family(tmp_path):
    codec = OpenVLAOFTCheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(
        handle,
        {"checkpoint_store_uri": str(tmp_path), "export_mode": "component_bundle"}
    )
    report = codec.verify_compatibility(
        artifact,
        OpenVLAOFTActionCodec().action_spec(),
        OpenVLAOFTObservationCodec().observation_spec(),
    )
    assert report.compatible is True

def test_verify_compatibility_wrong_family(tmp_path):
    from core.schemas.checkpoint import CheckpointArtifact
    codec = OpenVLAOFTCheckpointCodec()
    bad = CheckpointArtifact(
        checkpoint_id="x", artifact_uri="/tmp/x.pt",
        artifact_format="full_weights", checksum="abc",
        model_family="dummy_vla", extras={}
    )
    report = codec.verify_compatibility(
        bad,
        OpenVLAOFTActionCodec().action_spec(),
        OpenVLAOFTObservationCodec().observation_spec(),
    )
    assert report.compatible is False
