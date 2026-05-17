import time, numpy as np
from core.schemas.episode import EpisodeManifest
from core.schemas.frame import FrameRecord, ActionRecord, ObservationRef
from cloud.replay.online_buffer import OnlineBuffer
from cloud.replay.replay_index import ReplayIndex

def _make_manifest(episode_id="ep-1", task_id="task_a", num_frames=5):
    return EpisodeManifest(
        episode_id=episode_id, run_id="run-1", actor_id="actor-1",
        robot_id="r1", robot_type="sim", task_id=task_id,
        domain_id="sim", embodiment_id="sim_v1", model_family="dummy_vla",
        model_adapter_version="0.1", algorithm_id="bc", policy_version="v1",
        checkpoint_id="ckpt-1", observation_spec_hash="x", action_spec_hash="y",
        normalizer_spec_hash="z", start_time_ns=0, end_time_ns=1,
        num_frames=num_frames, control_hz=10.0, instruction="test",
        success=True, reward_summary=None, termination_reason="success",
        payload_uri="/tmp/ep1.zarr", metadata_uri="/tmp/ep1.parquet",
        reward_uri=None, intervention_segments=[], quality_flags={},
        payload_checksum=None, metadata_checksum=None,
        schema_version="1.0", policy_global_step=0, extras={}
    )

def test_online_buffer_add_and_count():
    buf = OnlineBuffer()
    buf.add_episode(_make_manifest("ep-1", "task_a", 10))
    buf.add_episode(_make_manifest("ep-2", "task_a", 5))
    assert buf.num_frames("task_a") == 15
    assert buf.num_frames("task_b") == 0

def test_online_buffer_sample_returns_manifests():
    buf = OnlineBuffer()
    buf.add_episode(_make_manifest("ep-1", "task_a", 10))
    samples = buf.sample(task_id="task_a", n=1)
    assert len(samples) == 1
    assert samples[0].episode_id == "ep-1"

def test_replay_index_frame_count():
    idx = ReplayIndex()
    idx.add_episode(_make_manifest("ep-1", "task_a", 10))
    assert idx.total_frames("task_a") == 10

def test_replay_index_list_tasks():
    idx = ReplayIndex()
    idx.add_episode(_make_manifest("ep-1", "task_a", 10))
    idx.add_episode(_make_manifest("ep-2", "task_b", 5))
    tasks = idx.list_tasks()
    assert set(tasks) == {"task_a", "task_b"}
