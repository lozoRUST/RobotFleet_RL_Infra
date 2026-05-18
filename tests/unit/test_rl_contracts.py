import numpy as np
import dataclasses
from core.schemas.specs import ModelCapability
from core.schemas.rl_transition import RLTransition, ReplayBatch


def test_model_capability_has_rl_fields():
    """Verify ModelCapability has all required RL fields."""
    cap = ModelCapability(
        supports_action_chunks=True,
        supports_continuous_actions=True,
        supports_discrete_action_tokens=False,
        supports_logprob=False,
        supports_value_head=False,
        supports_supervised_loss=True,
        supports_diffusion_or_flow_loss=False,
        supports_lora_export=False,
        supports_partial_weight_export=False,
        framework="torch",
        supports_q_value_head=False,
        supports_distributional_value=False,
        supports_iql_value_decomposition=False,
        supports_on_policy_logprob=False,
    )
    assert hasattr(cap, "supports_q_value_head")
    assert hasattr(cap, "supports_distributional_value")
    assert hasattr(cap, "supports_iql_value_decomposition")
    assert hasattr(cap, "supports_on_policy_logprob")
    assert cap.supports_q_value_head is False
    assert cap.supports_distributional_value is False
    assert cap.supports_iql_value_decomposition is False
    assert cap.supports_on_policy_logprob is False


def test_rl_transition_fields():
    """Verify RLTransition can be instantiated with all required fields."""
    t = RLTransition(
        episode_id="ep-1",
        frame_idx=0,
        obs={"state": np.zeros(7)},
        action=np.zeros(7),
        reward=1.0,
        next_obs={"state": np.ones(7)},
        done=False,
        discount=0.99,
        policy_version="v1",
        extras={}
    )
    assert t.episode_id == "ep-1"
    assert t.frame_idx == 0
    assert t.reward == 1.0
    assert t.discount == 0.99
    assert not t.done
    assert t.policy_version == "v1"
    assert isinstance(t.action, np.ndarray)
    assert isinstance(t.obs, dict)
    assert isinstance(t.next_obs, dict)


def test_rl_transition_is_dataclass():
    """Verify RLTransition is a proper dataclass."""
    assert dataclasses.is_dataclass(RLTransition)


def test_replay_batch_fields():
    """Verify ReplayBatch can be instantiated with all required fields."""
    batch = ReplayBatch(
        obs={"state": np.zeros((4, 7))},
        actions=np.zeros((4, 7)),
        rewards=np.ones(4),
        next_obs={"state": np.ones((4, 7))},
        dones=np.zeros(4, dtype=bool),
        discounts=0.99 * np.ones(4),
        policy_versions=["v1", "v1", "v1", "v1"],
        extras={}
    )
    assert batch.obs is not None
    assert batch.actions is not None
    assert batch.rewards is not None
    assert len(batch.policy_versions) == 4


def test_replay_batch_is_dataclass():
    """Verify ReplayBatch is a proper dataclass."""
    assert dataclasses.is_dataclass(ReplayBatch)


def test_value_bridge_is_protocol():
    """Verify ValueBridge protocol is properly defined."""
    from core.contracts.value_bridge import ValueBridge
    assert hasattr(ValueBridge, "compute_q_values")
    assert hasattr(ValueBridge, "compute_v_values")
    assert hasattr(ValueBridge, "compute_distributional_q")
    assert hasattr(ValueBridge, "compute_logprob")


def test_success_detector_is_protocol():
    """Verify SuccessDetector protocol is properly defined."""
    from core.contracts.reward_detector import SuccessDetector
    assert hasattr(SuccessDetector, "detect")


def test_reward_signal_is_protocol():
    """Verify RewardSignal protocol is properly defined."""
    from core.contracts.reward_detector import RewardSignal
    assert hasattr(RewardSignal, "compute")
