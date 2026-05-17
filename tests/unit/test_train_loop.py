from learner.train_loop import TrainLoop, TrainLoopConfig
from cloud.replay.online_buffer import OnlineBuffer
from cloud.sampler.task_balanced_sampler import TaskBalancedAdaptiveSampler
from core.registry.model_registry import ModelRegistry
from core.registry.algorithm_registry import AlgorithmRegistry

def _dummy_cfg():
    return {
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

def test_train_loop_runs_n_steps(tmp_path):
    model_stack = ModelRegistry.create(_dummy_cfg())
    algo = AlgorithmRegistry.create({"name": "bc", "plugin": "adapters.algorithms.bc.plugin.BCPlugin", "config": {}})
    buffer = OnlineBuffer()
    from tests.unit.test_replay import _make_manifest
    buffer.add_episode(_make_manifest("ep-1", "sim_task_a", 10))
    sampler = TaskBalancedAdaptiveSampler(
        task_ids=["sim_task_a"], window_size=10, alpha=1.5,
        online_ratio_min=0.2, online_ratio_max=0.8
    )
    cfg = TrainLoopConfig(
        publish_every_steps=5,
        batch_size=2,
        checkpoint_store_uri=str(tmp_path),
        max_steps=10,
    )
    loop = TrainLoop(model_stack=model_stack, algo=algo, online_buffer=buffer,
                     sampler=sampler, cfg=cfg)
    result = loop.run()
    assert result.total_steps == 10
    assert result.checkpoints_published >= 1
