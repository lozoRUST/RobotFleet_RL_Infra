import pytest, math, dataclasses
import numpy as np
from core.schemas.specs import ModelCapability
from adapters.algorithms.dr_dql.plugin import DRDQLPlugin

def _drdql_capable():
    return ModelCapability(
        supports_action_chunks=True, supports_continuous_actions=True,
        supports_discrete_action_tokens=False, supports_logprob=False,
        supports_value_head=False, supports_supervised_loss=True,
        supports_diffusion_or_flow_loss=False, supports_lora_export=False,
        supports_partial_weight_export=False, framework="torch",
        supports_q_value_head=True, supports_distributional_value=True,
        supports_iql_value_decomposition=False, supports_on_policy_logprob=False,
    )

def test_drdql_required_capabilities():
    plugin = DRDQLPlugin({})
    caps = plugin.required_model_capabilities()
    assert "supports_q_value_head" in caps
    assert "supports_supervised_loss" in caps

def test_drdql_distributional_optional():
    """DR-DQL with distributional_value=False falls back to standard MSE Q-loss."""
    cap = dataclasses.replace(_drdql_capable(), supports_distributional_value=False)
    DRDQLPlugin({}).validate_capability(cap)  # should not raise

def test_drdql_validate_fails_no_q_head():
    cap = dataclasses.replace(_drdql_capable(), supports_q_value_head=False)
    with pytest.raises(ValueError, match="supports_q_value_head"):
        DRDQLPlugin({}).validate_capability(cap)

def test_drdql_validate_fails_no_supervised_loss():
    cap = dataclasses.replace(_drdql_capable(), supports_supervised_loss=False)
    with pytest.raises(ValueError, match="supports_supervised_loss"):
        DRDQLPlugin({}).validate_capability(cap)

def test_drdql_sampling_offpolicy():
    plugin = DRDQLPlugin({})
    constraints = plugin.sampling_constraints()
    assert constraints.get("max_policy_lag_steps") == math.inf
    assert constraints.get("require_next_obs") is True

def test_drdql_loss_components(tmp_path):
    from adapters.algorithms.dr_dql.plugin import DRDQLPlugin, StubDRValueBridge
    from adapters.models.dummy_vla.training_bridge import DummyTrainingBridge
    from core.contracts.model_source_adapter import ModelSourceRef
    bridge = DummyTrainingBridge()
    source = ModelSourceRef("dummy_vla", "/tmp", "dummy", "none", {})
    handle = bridge.build_trainable_model(source, {})
    plugin = DRDQLPlugin({"bc_reg_weight": 0.1, "num_quantiles": 8})
    state = plugin.initialize(handle, {})
    batch = {
        "obs": {"state": np.zeros((4, 7))},
        "actions": np.zeros((4, 7)),
        "rewards": np.ones((4,)),
        "next_obs": {"state": np.zeros((4, 7))},
        "dones": np.zeros((4,), dtype=bool),
        "discounts": np.full((4,), 0.99),
    }
    stub_vb = StubDRValueBridge(num_quantiles=8)
    loss = plugin.compute_loss(handle, batch, state, stub_vb)
    assert "q_loss" in loss.extras
    assert "bc_reg_loss" in loss.extras
    assert loss.total >= 0.0
