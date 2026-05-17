"""
M0 acceptance test: sim actor generates episodes → replay buffer →
learner trains → checkpoint published → registry has stable checkpoint.
"""
import numpy as np
import time
from core.registry.model_registry import ModelRegistry
from core.registry.algorithm_registry import AlgorithmRegistry
from cloud.replay.online_buffer import OnlineBuffer
from cloud.sampler.task_balanced_sampler import TaskBalancedAdaptiveSampler
from actor.edge_client.episode_builder import EpisodeBuilder
from actor.edge_client.local_wal import LocalWAL
from actor.edge_client.uploader import EpisodeUploader
from cloud.replay.object_store import LocalObjectStore
from actor.runtime.action_chunk_executor import ActionChunkExecutor
from learner.train_loop import TrainLoop, TrainLoopConfig
from core.schemas.frame import ActionRecord

MODEL_CFG = {
    "family": "dummy_vla",
    "adapter_stack": {
        "source": "adapters.models.dummy_vla.source_adapter.DummySourceAdapter",
        "observation_codec": "adapters.models.dummy_vla.observation_codec.DummyObservationCodec",
        "action_codec": "adapters.models.dummy_vla.action_codec.DummyActionCodec",
        "data_bridge": "adapters.models.dummy_vla.data_bridge.DummyDataBridge",
        "training_bridge": "adapters.models.dummy_vla.training_bridge.DummyTrainingBridge",
        "checkpoint_codec": "adapters.models.dummy_vla.checkpoint_codec.DummyCheckpointCodec",
    }
}
ALGO_CFG = {"name": "bc", "plugin": "adapters.algorithms.bc.plugin.BCPlugin", "config": {}}


def _sim_episode(builder: EpisodeBuilder, executor: ActionChunkExecutor,
                 model_stack, tmp_path):
    """Simulates 10 control steps of a robot episode."""
    for step in range(10):
        obs = {
            "base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
            "state": np.random.randn(7).astype(np.float32),
            "prompt": "Pick up the cube",
        }
        if executor.should_requery_policy():
            raw_chunk = np.random.randn(8, 7)
            executor.set_chunk(raw_chunk, checkpoint_id="ckpt-init")
        raw_action = executor.next_action(t_ns=time.time_ns())
        action = ActionRecord(values=raw_action.tolist(), action_source="policy")
        builder.add_frame(obs=obs, action=action, reward=None,
                          done=(step == 9), intervention=False, t_ns=time.time_ns())
    manifest = builder.finalize(
        success=True, termination_reason="success",
        payload_uri=str(tmp_path / "obs.zarr"),
        metadata_uri=str(tmp_path / "meta.parquet"),
    )
    return manifest


def test_m0_closed_loop(tmp_path):
    model_stack = ModelRegistry.create(MODEL_CFG)
    algo = AlgorithmRegistry.create(ALGO_CFG)
    store = LocalObjectStore(str(tmp_path / "store"))
    wal = LocalWAL(str(tmp_path / "wal"))
    uploader = EpisodeUploader(store, wal)
    online_buffer = OnlineBuffer()
    executor = ActionChunkExecutor(action_horizon=8, action_dim=7, requery_at_step=4)

    # --- Actor phase: generate 3 episodes ---
    for i in range(3):
        builder = EpisodeBuilder(
            run_id="run-e2e", actor_id="actor-sim", robot_id="r0",
            robot_type="sim", task_id="sim_task_a",
            domain_id="sim", embodiment_id="sim_v1",
            model_family="dummy_vla", model_adapter_version="0.1",
            algorithm_id="bc", policy_version="v0", checkpoint_id="ckpt-init",
            observation_spec_hash="x", action_spec_hash="y",
            normalizer_spec_hash="z", instruction="Pick up the cube",
            control_hz=10.0,
        )
        manifest = _sim_episode(builder, executor, model_stack, tmp_path)
        event = uploader.upload(manifest)
        online_buffer.add_episode(manifest)
        assert event.num_frames == 10

    assert online_buffer.num_frames("sim_task_a") == 30

    # --- Learner phase: train for 50 steps, publish every 25 ---
    sampler = TaskBalancedAdaptiveSampler(
        task_ids=["sim_task_a"], window_size=50, alpha=1.5,
        online_ratio_min=0.2, online_ratio_max=0.8
    )
    cfg = TrainLoopConfig(
        publish_every_steps=25,
        batch_size=4,
        checkpoint_store_uri=str(tmp_path / "checkpoints"),
        max_steps=50,
    )
    loop = TrainLoop(model_stack=model_stack, algo=algo, online_buffer=online_buffer,
                     sampler=sampler, cfg=cfg)
    result = loop.run()

    assert result.total_steps == 50
    assert result.checkpoints_published == 2
    latest = loop.registry.get_latest_stable()
    assert latest is not None
    assert latest.rollout_status == "stable"
    assert latest.global_step == 50
