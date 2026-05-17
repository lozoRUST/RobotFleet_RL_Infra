import json
import dataclasses
import pytest
from actor.edge_client.local_wal import LocalWAL
from actor.edge_client.uploader import retry_pending_uploads
from cloud.replay.object_store import LocalObjectStore
from core.schemas.episode import EpisodeManifest


def _make_manifest(episode_id="ep-wal-1", task_id="task_a", num_frames=5):
    return EpisodeManifest(
        episode_id=episode_id,
        run_id="run-wal",
        actor_id="actor-1",
        robot_id="r1",
        robot_type="sim",
        task_id=task_id,
        domain_id="sim",
        embodiment_id="sim_v1",
        model_family="dummy_vla",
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
        instruction="test",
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


def test_wal_recovery_replays_pending(tmp_path):
    """Write manifests to WAL directly (simulating upload failure), retry, verify store."""
    wal = LocalWAL(str(tmp_path / "wal"))
    store = LocalObjectStore(str(tmp_path / "store"))

    # Simulate upload failure: write 2 manifests to WAL but don't upload to store
    m1 = _make_manifest("ep-wal-1")
    m2 = _make_manifest("ep-wal-2")
    wal.append(m1)
    wal.append(m2)

    # Verify WAL has 2 pending entries
    assert len(wal.list_pending()) == 2

    # Retry: should upload both and clear WAL
    replayed = retry_pending_uploads(store, wal)
    assert replayed == 2

    # WAL should now be empty
    assert len(wal.list_pending()) == 0

    # Store should have the manifests
    key1 = f"episodes/{m1.run_id}/{m1.task_id}/{m1.episode_id}/manifest.json"
    key2 = f"episodes/{m2.run_id}/{m2.task_id}/{m2.episode_id}/manifest.json"
    assert store.exists(key1)
    assert store.exists(key2)
