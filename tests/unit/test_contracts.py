import inspect
from core.contracts.model_source_adapter import ModelSourceAdapter
from core.contracts.algorithm_plugin import AlgorithmPlugin, LossParts
from core.contracts.replay_store import ReplayStore, SampleSpec

def test_model_source_adapter_is_protocol():
    assert hasattr(ModelSourceAdapter, 'resolve_source')
    assert hasattr(ModelSourceAdapter, 'inspect_capabilities')

def test_algorithm_plugin_is_protocol():
    assert hasattr(AlgorithmPlugin, 'required_sample_fields')
    assert hasattr(AlgorithmPlugin, 'compute_loss')

def test_loss_parts_fields():
    lp = LossParts(total=0.5, by_task={"task_a": 0.5}, extras={})
    assert lp.total == 0.5

def test_sample_spec_fields():
    ss = SampleSpec(task_ids=["task_a"], batch_size=8, online_fraction=0.6,
                    max_policy_lag_steps=5000)
    assert ss.batch_size == 8
