import json
import os

import numpy as np
import pytest

from adapters.models.openpi.data_bridge_lerobot import OpenPIDataBridge
from core.contracts.replay_store import SampleSpec
from core.schemas.episode import EpisodeManifest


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
        model_family="openpi",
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


def test_materialize_creates_data_and_meta_dirs(tmp_path):
    bridge = OpenPIDataBridge()
    manifests = [_make_manifest("ep-1"), _make_manifest("ep-2")]
    out = bridge.materialize_dataset(manifests, str(tmp_path / "dataset"), "lerobot")
    assert os.path.isdir(os.path.join(out, "data"))
    assert os.path.isdir(os.path.join(out, "meta"))


def test_materialize_writes_meta_info(tmp_path):
    bridge = OpenPIDataBridge()
    manifests = [_make_manifest("ep-1"), _make_manifest("ep-2")]
    out = bridge.materialize_dataset(manifests, str(tmp_path / "dataset"), "lerobot")
    info_path = os.path.join(out, "meta", "info.json")
    assert os.path.isfile(info_path)
    with open(info_path) as f:
        info = json.load(f)
    assert info["num_episodes"] == 2
    assert info["total_frames"] == 10  # 5 + 5


def test_materialize_computes_total_frames(tmp_path):
    bridge = OpenPIDataBridge()
    manifests = [
        _make_manifest("ep-1", num_frames=3),
        _make_manifest("ep-2", num_frames=7),
    ]
    out = bridge.materialize_dataset(manifests, str(tmp_path / "dataset"), "lerobot")
    info_path = os.path.join(out, "meta", "info.json")
    with open(info_path) as f:
        info = json.load(f)
    assert info["total_frames"] == 10


def test_build_training_batch_has_libero_keys():
    bridge = OpenPIDataBridge()
    spec = SampleSpec(
        task_ids=["task_a"],
        batch_size=4,
        online_fraction=0.5,
        max_policy_lag_steps=5000,
    )
    batch = bridge.build_training_batch([spec], None)
    assert "observation/image" in batch
    assert "observation/wrist_image" in batch
    assert "observation/state" in batch
    assert "prompt" in batch
    assert "action" in batch


def test_build_training_batch_correct_shapes():
    bridge = OpenPIDataBridge()
    batch_size = 4
    spec = SampleSpec(
        task_ids=["task_a"],
        batch_size=batch_size,
        online_fraction=0.5,
        max_policy_lag_steps=5000,
    )
    batch = bridge.build_training_batch([spec], None)
    assert batch["observation/image"].shape == (batch_size, 224, 224, 3)
    assert batch["observation/wrist_image"].shape == (batch_size, 224, 224, 3)
    assert batch["observation/state"].shape == (batch_size, 8)
    assert len(batch["prompt"]) == batch_size
    assert batch["action"].shape == (batch_size, 16, 32)


def test_build_training_batch_correct_dtypes():
    bridge = OpenPIDataBridge()
    spec = SampleSpec(
        task_ids=["task_a"],
        batch_size=4,
        online_fraction=0.5,
        max_policy_lag_steps=5000,
    )
    batch = bridge.build_training_batch([spec], None)
    assert batch["observation/image"].dtype == np.uint8
    assert batch["observation/wrist_image"].dtype == np.uint8
    assert batch["observation/state"].dtype == np.float32
    assert batch["action"].dtype == np.float32


def test_build_training_iterator_yields_batches():
    bridge = OpenPIDataBridge()
    spec = SampleSpec(
        task_ids=["task_a"],
        batch_size=2,
        online_fraction=0.5,
        max_policy_lag_steps=5000,
    )
    it = bridge.build_training_iterator([spec], None)
    batch = next(it)
    assert "observation/image" in batch
    assert "action" in batch
    # Verify it can yield multiple times
    batch2 = next(it)
    assert "observation/image" in batch2


def test_supports_streaming():
    assert OpenPIDataBridge().supports_streaming() is True
