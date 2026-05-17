import numpy as np
from core.schemas.specs import ModelCapability
from adapters.algorithms.bc.plugin import BCPlugin

def _dummy_capability():
    return ModelCapability(
        supports_action_chunks=True, supports_continuous_actions=True,
        supports_discrete_action_tokens=False, supports_logprob=False,
        supports_value_head=False, supports_supervised_loss=True,
        supports_diffusion_or_flow_loss=False, supports_lora_export=False,
        supports_partial_weight_export=False, framework="torch"
    )

def test_bc_required_fields():
    plugin = BCPlugin({})
    fields = plugin.required_sample_fields()
    assert "observation" in fields
    assert "action" in fields

def test_bc_required_capabilities():
    plugin = BCPlugin({})
    caps = plugin.required_model_capabilities()
    assert "supports_supervised_loss" in caps

def test_bc_validate_capability_passes():
    plugin = BCPlugin({})
    plugin.validate_capability(_dummy_capability())  # should not raise

def test_bc_validate_capability_fails_no_supervised_loss():
    import pytest
    plugin = BCPlugin({})
    cap = _dummy_capability()
    cap_dict = cap.__dict__.copy()
    cap_dict["supports_supervised_loss"] = False
    from core.schemas.specs import ModelCapability
    bad_cap = ModelCapability(**cap_dict)
    with pytest.raises(ValueError, match="supervised_loss"):
        plugin.validate_capability(bad_cap)

def test_bc_compute_loss_shape(tmp_path):
    from adapters.models.dummy_vla.training_bridge import DummyTrainingBridge
    from core.contracts.model_source_adapter import ModelSourceRef
    bridge = DummyTrainingBridge()
    source = ModelSourceRef("dummy_vla", "/tmp", "dummy", "none", {})
    handle = bridge.build_trainable_model(source, {})
    plugin = BCPlugin({})
    state = plugin.initialize(handle, {})
    batch = {"state": np.zeros((2, 7)), "action": np.zeros((2, 7))}
    loss = plugin.compute_loss(handle, batch, state, bridge)
    assert loss.total >= 0.0
