import pytest
from core.schemas.specs import ModelCapability
from adapters.algorithms.ppo.plugin import PPOPlugin
from adapters.algorithms.grpo.plugin import GRPOPlugin

def _no_logprob_cap():
    return ModelCapability(
        supports_action_chunks=True, supports_continuous_actions=True,
        supports_discrete_action_tokens=False, supports_logprob=False,
        supports_value_head=False, supports_supervised_loss=True,
        supports_diffusion_or_flow_loss=False, supports_lora_export=False,
        supports_partial_weight_export=False, framework="torch",
        supports_q_value_head=False, supports_distributional_value=False,
        supports_iql_value_decomposition=False, supports_on_policy_logprob=False,
    )

def test_ppo_fails_on_dummy_vla():
    with pytest.raises(ValueError, match="supports_on_policy_logprob"):
        PPOPlugin({}).validate_capability(_no_logprob_cap())

def test_grpo_fails_on_dummy_vla():
    with pytest.raises(ValueError, match="supports_on_policy_logprob"):
        GRPOPlugin({}).validate_capability(_no_logprob_cap())

def test_ppo_compute_loss_raises_not_implemented():
    from adapters.models.dummy_vla.training_bridge import DummyTrainingBridge
    from core.contracts.model_source_adapter import ModelSourceRef
    bridge = DummyTrainingBridge()
    source = ModelSourceRef("dummy_vla", "/tmp", "dummy", "none", {})
    handle = bridge.build_trainable_model(source, {})
    plugin = PPOPlugin({})
    state = plugin.initialize(handle, {})
    with pytest.raises(NotImplementedError, match="GAE"):
        plugin.compute_loss(handle, {}, state, None)

def test_grpo_compute_loss_raises_not_implemented():
    from adapters.models.dummy_vla.training_bridge import DummyTrainingBridge
    from core.contracts.model_source_adapter import ModelSourceRef
    bridge = DummyTrainingBridge()
    source = ModelSourceRef("dummy_vla", "/tmp", "dummy", "none", {})
    handle = bridge.build_trainable_model(source, {})
    plugin = GRPOPlugin({})
    state = plugin.initialize(handle, {})
    with pytest.raises(NotImplementedError, match="normalized group rewards"):
        plugin.compute_loss(handle, {}, state, None)

def test_ppo_sampling_constraints_strict():
    assert PPOPlugin({}).sampling_constraints()["max_policy_lag_steps"] == 0

def test_grpo_required_capabilities():
    assert "supports_on_policy_logprob" in GRPOPlugin({}).required_model_capabilities()
