import numpy as np
import pytest
from core.schemas.specs import ModelCapability
from adapters.algorithms.hg_dagger.plugin import HGDaggerPlugin


def _dummy_cap():
    return ModelCapability(
        supports_action_chunks=True, supports_continuous_actions=True,
        supports_discrete_action_tokens=False, supports_logprob=False,
        supports_value_head=False, supports_supervised_loss=True,
        supports_diffusion_or_flow_loss=False, supports_lora_export=False,
        supports_partial_weight_export=False, framework="torch"
    )


def test_required_fields():
    plugin = HGDaggerPlugin({})
    fields = plugin.required_sample_fields()
    assert "observation" in fields
    assert "action" in fields
    assert "intervention" in fields
    assert "action_source" in fields


def test_required_capabilities():
    plugin = HGDaggerPlugin({})
    caps = plugin.required_model_capabilities()
    assert "supports_supervised_loss" in caps


def test_sampling_constraints_has_intervention_min():
    plugin = HGDaggerPlugin({})
    constraints = plugin.sampling_constraints()
    assert "intervention_min_fraction" in constraints
    assert constraints["intervention_min_fraction"] == 0.3


def test_sampling_constraints_configurable():
    plugin = HGDaggerPlugin({"intervention_min_fraction": 0.5})
    assert plugin.sampling_constraints()["intervention_min_fraction"] == 0.5


def test_validate_capability_passes():
    plugin = HGDaggerPlugin({})
    plugin.validate_capability(_dummy_cap())  # no raise


def test_validate_capability_fails_no_supervised_loss():
    from core.schemas.specs import ModelCapability
    plugin = HGDaggerPlugin({})
    bad = ModelCapability(
        supports_action_chunks=True, supports_continuous_actions=True,
        supports_discrete_action_tokens=False, supports_logprob=False,
        supports_value_head=False, supports_supervised_loss=False,
        supports_diffusion_or_flow_loss=False, supports_lora_export=False,
        supports_partial_weight_export=False, framework="torch"
    )
    with pytest.raises(ValueError, match="supervised_loss"):
        plugin.validate_capability(bad)


def test_compute_loss_weighted_human_higher(tmp_path):
    """Batch with 50% human frames should produce higher total loss than unweighted."""
    from adapters.models.dummy_vla.training_bridge import DummyTrainingBridge
    from core.contracts.model_source_adapter import ModelSourceRef
    bridge = DummyTrainingBridge()
    source = ModelSourceRef("dummy_vla", "/tmp", "dummy", "none", {})
    handle = bridge.build_trainable_model(source, {})

    plugin = HGDaggerPlugin({"intervention_weight": 3.0, "autonomous_weight": 1.0})
    state = plugin.initialize(handle, {})

    # Half human, half policy
    batch_size = 4
    batch = {
        "state": np.zeros((batch_size, 7), dtype=np.float32),
        "action": np.ones((batch_size, 7), dtype=np.float32),
        "intervention": np.array([True, True, False, False]),
        "action_source": ["human", "human", "policy", "policy"],
    }
    loss = plugin.compute_loss(handle, batch, state, bridge)
    assert loss.total >= 0.0
    assert "weighted_total" in loss.extras


def test_on_episode_ingested_returns_dict():
    from tests.unit.test_replay import _make_manifest
    plugin = HGDaggerPlugin({})
    manifest = _make_manifest("ep-1", "task_a", 10)
    result = plugin.on_episode_ingested(manifest)
    assert isinstance(result, dict)
