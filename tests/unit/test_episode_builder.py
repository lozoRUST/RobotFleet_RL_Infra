import numpy as np
import time
from actor.edge_client.episode_builder import EpisodeBuilder
from core.schemas.frame import ActionRecord


def test_episode_builder_adds_frames():
    builder = EpisodeBuilder(
        run_id="run-1", actor_id="actor-1", robot_id="r1", robot_type="sim",
        task_id="task_a", domain_id="sim", embodiment_id="sim_v1",
        model_family="dummy_vla", model_adapter_version="0.1",
        algorithm_id="bc", policy_version="v1", checkpoint_id="ckpt-1",
        observation_spec_hash="x", action_spec_hash="y",
        normalizer_spec_hash="z", instruction="test", control_hz=10.0,
    )
    obs = {"base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8), "state": np.zeros(7)}
    action = ActionRecord(values=[0.0]*56, action_source="policy")
    builder.add_frame(obs=obs, action=action, reward=None, done=False,
                      intervention=False, t_ns=time.time_ns())
    builder.add_frame(obs=obs, action=action, reward=1.0, done=True,
                      intervention=False, t_ns=time.time_ns())
    assert builder.num_frames() == 2


def test_episode_builder_finalize(tmp_path):
    builder = EpisodeBuilder(
        run_id="run-1", actor_id="actor-1", robot_id="r1", robot_type="sim",
        task_id="task_a", domain_id="sim", embodiment_id="sim_v1",
        model_family="dummy_vla", model_adapter_version="0.1",
        algorithm_id="bc", policy_version="v1", checkpoint_id="ckpt-1",
        observation_spec_hash="x", action_spec_hash="y",
        normalizer_spec_hash="z", instruction="test", control_hz=10.0,
    )
    obs = {"base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8), "state": np.zeros(7)}
    action = ActionRecord(values=[0.0]*56, action_source="policy")
    builder.add_frame(obs=obs, action=action, reward=1.0, done=True,
                      intervention=False, t_ns=time.time_ns())
    manifest = builder.finalize(
        success=True, termination_reason="success",
        payload_uri=str(tmp_path / "obs.zarr"),
        metadata_uri=str(tmp_path / "meta.parquet"),
    )
    assert manifest.num_frames == 1
    assert manifest.success is True
