import pytest
import random
from cloud.replay.replay_index import ReplayIndex
from core.schemas.episode import EpisodeManifest, InterventionSegment


def _make_manifest(episode_id="ep-1", task_id="task_a", num_frames=20,
                   intervention_segments=None):
    return EpisodeManifest(
        episode_id=episode_id, run_id="run-1", actor_id="actor-1",
        robot_id="r1", robot_type="sim", task_id=task_id,
        domain_id="sim", embodiment_id="sim_v1", model_family="dummy_vla",
        model_adapter_version="0.1", algorithm_id="bc", policy_version="v1",
        checkpoint_id="ckpt-1", observation_spec_hash="x", action_spec_hash="y",
        normalizer_spec_hash="z", start_time_ns=0, end_time_ns=1,
        num_frames=num_frames, control_hz=10.0, instruction="test",
        success=True, reward_summary=None, termination_reason="success",
        payload_uri="/tmp/obs.zarr", metadata_uri="/tmp/meta.parquet",
        reward_uri=None, intervention_segments=intervention_segments or [],
        quality_flags={}, payload_checksum=None, metadata_checksum=None,
        schema_version="1.0", policy_global_step=0, extras={}
    )


def _make_seg(start, end):
    return InterventionSegment(
        start_frame=start, end_frame=end,
        intervention_type="teleop_takeover",
        operator_id="op1", reason="fix", quality="usable"
    )


def test_num_intervention_frames_no_interventions():
    idx = ReplayIndex()
    idx.add_episode(_make_manifest("ep-1", "task_a", 10, []))
    assert idx.num_intervention_frames("task_a") == 0


def test_num_intervention_frames_counts_spans():
    idx = ReplayIndex()
    segs = [_make_seg(2, 5), _make_seg(8, 10)]  # 3 + 2 = 5 frames
    idx.add_episode(_make_manifest("ep-1", "task_a", 20, segs))
    assert idx.num_intervention_frames("task_a") == 5


def test_num_intervention_frames_accumulates_across_episodes():
    idx = ReplayIndex()
    idx.add_episode(_make_manifest("ep-1", "task_a", 20, [_make_seg(0, 5)]))  # 5
    idx.add_episode(_make_manifest("ep-2", "task_a", 20, [_make_seg(0, 3)]))  # 3
    assert idx.num_intervention_frames("task_a") == 8


def test_sample_interventions_returns_only_intervention_episodes():
    idx = ReplayIndex()
    idx.add_episode(_make_manifest("ep-no", "task_a", 10, []))
    idx.add_episode(_make_manifest("ep-yes", "task_a", 10, [_make_seg(0, 3)]))
    samples = idx.sample_interventions("task_a", n=10)
    assert all(len(m.intervention_segments) > 0 for m in samples)
    assert all(m.episode_id == "ep-yes" for m in samples)


def test_sample_interventions_empty_if_none():
    idx = ReplayIndex()
    idx.add_episode(_make_manifest("ep-1", "task_a", 10, []))
    samples = idx.sample_interventions("task_a", n=5)
    assert samples == []
