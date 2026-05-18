from core.validation.algorithm_capability_guard import AlgorithmCapabilityGuard, ALGORITHM_CAPABILITY_MATRIX

def test_matrix_covers_all_algorithms():
    expected = {"bc", "hg_dagger", "recap", "iql", "dr_dql", "ppo", "grpo"}
    assert expected == set(ALGORITHM_CAPABILITY_MATRIX.keys())

def test_iql_requires_q_and_v():
    caps = AlgorithmCapabilityGuard.describe("iql")
    assert "supports_q_value_head" in caps
    assert "supports_iql_value_decomposition" in caps

def test_ppo_requires_logprob():
    caps = AlgorithmCapabilityGuard.describe("ppo")
    assert "supports_on_policy_logprob" in caps
    assert "supports_value_head" in caps

def test_bc_only_needs_supervised_loss():
    caps = AlgorithmCapabilityGuard.describe("bc")
    assert caps == {"supports_supervised_loss"}
