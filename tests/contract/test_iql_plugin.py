import pytest, math, dataclasses
import numpy as np
from core.schemas.specs import ModelCapability
from adapters.algorithms.iql.plugin import IQLPlugin

def _iql_capable():
    return ModelCapability(
        supports_action_chunks=True, supports_continuous_actions=True,
        supports_discrete_action_tokens=False, supports_logprob=False,
        supports_value_head=False, supports_supervised_loss=True,
        supports_diffusion_or_flow_loss=False, supports_lora_export=False,
        supports_partial_weight_export=False, framework="torch",
        supports_q_value_head=True, supports_distributional_value=False,
        supports_iql_value_decomposition=True, supports_on_policy_logprob=False,
    )

def test_iql_required_capabilities():
    plugin = IQLPlugin({})
    caps = plugin.required_model_capabilities()
    assert "supports_q_value_head" in caps
    assert "supports_iql_value_decomposition" in caps

def test_iql_required_sample_fields():
    plugin = IQLPlugin({})
    fields = plugin.required_sample_fields()
    assert "rewards" in fields
    assert "next_obs" in fields
    assert "dones" in fields

def test_iql_validate_capability_passes():
    IQLPlugin({}).validate_capability(_iql_capable())

def test_iql_validate_capability_fails_no_q_head():
    import dataclasses
    cap = dataclasses.replace(_iql_capable(), supports_q_value_head=False)
    with pytest.raises(ValueError, match="supports_q_value_head"):
        IQLPlugin({}).validate_capability(cap)

def test_iql_validate_capability_fails_no_value_decomp():
    import dataclasses
    cap = dataclasses.replace(_iql_capable(), supports_iql_value_decomposition=False)
    with pytest.raises(ValueError, match="supports_iql_value_decomposition"):
        IQLPlugin({}).validate_capability(cap)

def test_iql_sampling_allows_off_policy():
    plugin = IQLPlugin({})
    constraints = plugin.sampling_constraints()
    assert constraints.get("max_policy_lag_steps") == math.inf
    assert constraints.get("require_next_obs") is True
    assert constraints.get("n_step", 1) >= 1

def test_iql_compute_loss_structure(tmp_path):
    """IQL returns LossParts with three sub-losses: v_loss, q_loss, actor_loss."""
    from adapters.algorithms.iql.plugin import IQLPlugin, StubValueBridge
    from adapters.models.dummy_vla.training_bridge import DummyTrainingBridge
    from core.contracts.model_source_adapter import ModelSourceRef
    bridge = DummyTrainingBridge()
    source = ModelSourceRef("dummy_vla", "/tmp", "dummy", "none", {})
    handle = bridge.build_trainable_model(source, {})
    plugin = IQLPlugin({"expectile": 0.7, "temperature": 3.0})
    state = plugin.initialize(handle, {})
    batch = {
        "obs": {"state": np.zeros((4, 7))},
        "actions": np.zeros((4, 7)),
        "rewards": np.ones((4,)),
        "next_obs": {"state": np.zeros((4, 7))},
        "dones": np.zeros((4,), dtype=bool),
        "discounts": np.full((4,), 0.99),
    }
    stub_vb = StubValueBridge()
    loss = plugin.compute_loss(handle, batch, state, stub_vb)
    assert "v_loss" in loss.extras
    assert "q_loss" in loss.extras
    assert "actor_loss" in loss.extras
    assert loss.total >= 0.0
