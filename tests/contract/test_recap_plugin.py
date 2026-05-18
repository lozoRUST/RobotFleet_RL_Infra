import pytest
import numpy as np
from core.schemas.specs import ModelCapability
from adapters.algorithms.recap.plugin import RECAPPlugin


def _recap_capable():
    return ModelCapability(
        supports_supervised_loss=True,
        framework="torch",
    )


def test_recap_required_fields():
    plugin = RECAPPlugin({})
    fields = plugin.required_sample_fields()
    assert "reward" in fields
    assert "success_signal" in fields
    assert "obs" in fields
    assert "actions" in fields


def test_recap_validate_passes():
    RECAPPlugin({}).validate_capability(_recap_capable())


def test_recap_validate_fails_no_supervised_loss():
    import dataclasses
    cap = dataclasses.replace(_recap_capable(), supports_supervised_loss=False)
    with pytest.raises(ValueError, match="supports_supervised_loss"):
        RECAPPlugin({}).validate_capability(cap)


def test_recap_sampling_allows_recent_off_policy():
    plugin = RECAPPlugin({})
    constraints = plugin.sampling_constraints()
    assert constraints.get("max_policy_lag_steps", 0) > 0


def test_recap_loss_is_reward_weighted(tmp_path):
    from adapters.models.dummy_vla.training_bridge import DummyTrainingBridge
    from core.contracts.model_source_adapter import ModelSourceRef
    from core.contracts.algorithm_plugin import AlgorithmState
    bridge = DummyTrainingBridge()
    source = ModelSourceRef("dummy_vla", "/tmp", "dummy", "none", {})
    handle = bridge.build_trainable_model(source, {})
    plugin = RECAPPlugin({"reward_weight_temperature": 1.0})
    state = plugin.initialize(handle, {})
    batch = {
        "obs": {"state": np.zeros((4, 7))},
        "actions": np.random.randn(4, 7).astype(np.float32),
        "state": np.zeros((4, 7)),
        "action": np.random.randn(4, 7).astype(np.float32),
        "reward": np.array([1.0, 0.0, 1.0, 0.5]),
        "success_signal": np.array([True, False, True, False]),
    }
    loss = plugin.compute_loss(handle, batch, state, bridge)
    assert loss.total >= 0.0
    assert "reward_weighted_bc_loss" in loss.extras
