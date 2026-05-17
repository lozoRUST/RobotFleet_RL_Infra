import os
import pytest
import numpy as np
from adapters.models.openvla_oft.data_bridge_rlds import OpenVLAOFTDataBridge
from core.schemas.episode import EpisodeManifest
from core.contracts.replay_store import SampleSpec


def _make_manifest(episode_id="ep-1", task_id="task_a", num_frames=5):
    return EpisodeManifest(
        episode_id=episode_id,
        run_id="run-1",
        actor_id="actor-1",
        robot_id="r1",
        robot_type="sim",
        task_id=task_id,
        domain_id="sim",
        embodiment_id="sim_v1",
        model_family="openvla_oft",
        model_adapter_version="0.1",
        algorithm_id="bc",
        policy_version="v1",
        checkpoint_id="ckpt-1",
        observation_spec_hash="x",
        action_spec_hash="y",
        normalizer_spec_hash="z",
        start_time_ns=0,
        end_time_ns=1,
        num_frames=num_frames,
        control_hz=10.0,
        instruction="pick up block",
        success=True,
        reward_summary=None,
        termination_reason="success",
        payload_uri="/tmp/obs.zarr",
        metadata_uri="/tmp/meta.parquet",
        reward_uri=None,
        intervention_segments=[],
        quality_flags={},
        payload_checksum=None,
        metadata_checksum=None,
        schema_version="1.0",
        policy_global_step=0,
        extras={},
    )


def test_materialize_creates_tfrecord_files(tmp_path):
    bridge = OpenVLAOFTDataBridge()
    manifests = [_make_manifest("ep-1"), _make_manifest("ep-2")]
    out = bridge.materialize_dataset(manifests, str(tmp_path / "rlds"), "rlds")
    # Should create at least 1 .tfrecord file
    tfrecords = list((tmp_path / "rlds").glob("*.tfrecord"))
    assert len(tfrecords) >= 1


def test_materialize_returns_output_uri(tmp_path):
    bridge = OpenVLAOFTDataBridge()
    manifests = [_make_manifest("ep-1")]
    out_uri = str(tmp_path / "rlds")
    result = bridge.materialize_dataset(manifests, out_uri, "rlds")
    assert result == out_uri


def test_build_training_batch_has_required_keys():
    bridge = OpenVLAOFTDataBridge()
    spec = SampleSpec(
        task_ids=["task_a"],
        batch_size=2,
        online_fraction=0.5,
        max_policy_lag_steps=5000,
    )
    batch = bridge.build_training_batch([spec], None)
    assert "pixel_values" in batch
    assert "labels" in batch


def test_build_training_iterator_yields():
    bridge = OpenVLAOFTDataBridge()
    spec = SampleSpec(
        task_ids=["task_a"],
        batch_size=2,
        online_fraction=0.5,
        max_policy_lag_steps=5000,
    )
    it = bridge.build_training_iterator([spec], None)
    batch = next(it)
    assert "pixel_values" in batch


def test_supports_streaming():
    assert OpenVLAOFTDataBridge().supports_streaming() is True
