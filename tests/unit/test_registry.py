from core.registry.model_registry import ModelAdapterStack, ModelRegistry
from core.registry.algorithm_registry import AlgorithmRegistry

def test_model_registry_roundtrip(tmp_path):
    cfg = {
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
    stack = ModelRegistry.create(cfg)
    assert stack.family == "dummy_vla"
    assert stack.source is not None

def test_algorithm_registry_bc():
    cfg = {"name": "bc", "plugin": "adapters.algorithms.bc.plugin.BCPlugin", "config": {}}
    plugin = AlgorithmRegistry.create(cfg)
    assert plugin.name == "bc"
    assert "observation" in plugin.required_sample_fields()
