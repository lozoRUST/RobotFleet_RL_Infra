"""
Multi-actor stress load test.
Spawns 4-10 concurrent actors in threads, each generating 10 episodes.
Verifies: total_frames are bounded and WAL is empty at the end.
"""
import threading, time, numpy as np
import pytest
from actor.edge_client.episode_builder import EpisodeBuilder
from actor.edge_client.local_wal import LocalWAL
from actor.edge_client.uploader import EpisodeUploader
from cloud.replay.object_store import LocalObjectStore
from cloud.replay.online_buffer import OnlineBuffer
from cloud.replay.replay_index import ReplayIndex
from core.schemas.frame import ActionRecord


NUM_ACTORS = 5
EPISODES_PER_ACTOR = 10
FRAMES_PER_EPISODE = 5


def _run_actor(actor_id: str, store: LocalObjectStore, wal: LocalWAL,
               online_buffer: OnlineBuffer, replay_index: ReplayIndex,
               errors: list):
    """Simulate one actor generating EPISODES_PER_ACTOR episodes."""
    try:
        uploader = EpisodeUploader(store, wal)
        for ep_idx in range(EPISODES_PER_ACTOR):
            builder = EpisodeBuilder(
                run_id="stress-run", actor_id=actor_id,
                robot_id=f"robot-{actor_id}", robot_type="sim",
                task_id="stress_task", domain_id="sim", embodiment_id="sim_v1",
                model_family="dummy_vla", model_adapter_version="0.1",
                algorithm_id="bc", policy_version="v0", checkpoint_id="ckpt-stress",
                observation_spec_hash="x", action_spec_hash="y",
                normalizer_spec_hash="z", instruction="stress test",
                control_hz=10.0,
            )
            obs = {"base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
                   "state": np.zeros(7, dtype=np.float32)}
            action = ActionRecord(values=[0.0] * 56, action_source="policy")
            for frame_idx in range(FRAMES_PER_EPISODE):
                builder.add_frame(
                    obs=obs, action=action, reward=None,
                    done=(frame_idx == FRAMES_PER_EPISODE - 1),
                    intervention=False, t_ns=time.time_ns(),
                )
            manifest = builder.finalize(
                success=True, termination_reason="success",
                payload_uri="/tmp/stress_obs.zarr",
                metadata_uri="/tmp/stress_meta.parquet",
            )
            event = uploader.upload(manifest)
            online_buffer.add_episode(manifest)
            replay_index.add_episode(manifest)
    except Exception as e:
        errors.append(f"{actor_id}: {e}")


def test_multi_actor_stress(tmp_path):
    store = LocalObjectStore(str(tmp_path / "store"))
    wal = LocalWAL(str(tmp_path / "wal"))
    online_buffer = OnlineBuffer()
    replay_index = ReplayIndex()
    errors = []

    threads = [
        threading.Thread(
            target=_run_actor,
            args=(f"actor-{i}", store, wal, online_buffer, replay_index, errors),
        )
        for i in range(NUM_ACTORS)
    ]

    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)

    # Verify no errors
    assert errors == [], f"Actor errors: {errors}"

    # Verify total frames bounded (NUM_ACTORS * EPISODES_PER_ACTOR * FRAMES_PER_EPISODE)
    expected_frames = NUM_ACTORS * EPISODES_PER_ACTOR * FRAMES_PER_EPISODE
    actual_frames = replay_index.total_frames("stress_task")
    assert actual_frames == expected_frames, (
        f"Expected {expected_frames} frames, got {actual_frames}"
    )

    # Verify WAL is empty (all episodes uploaded and marked done)
    pending = wal.list_pending()
    assert len(pending) == 0, f"WAL not empty: {len(pending)} pending entries"

    # Verify online buffer has all episodes
    buffer_frames = online_buffer.num_frames("stress_task")
    assert buffer_frames == expected_frames
