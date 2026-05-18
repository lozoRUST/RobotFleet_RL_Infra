from __future__ import annotations
from core.schemas.specs import ModelCapability

# Algorithm capability matrix — documents required capabilities for each algorithm
ALGORITHM_CAPABILITY_MATRIX = {
    "bc":        {"supports_supervised_loss"},
    "hg_dagger": {"supports_supervised_loss"},
    "recap":     {"supports_supervised_loss"},
    "iql":       {"supports_q_value_head", "supports_iql_value_decomposition"},
    "dr_dql":    {"supports_q_value_head", "supports_supervised_loss"},
    "ppo":       {"supports_on_policy_logprob", "supports_value_head"},
    "grpo":      {"supports_on_policy_logprob"},
}


class AlgorithmCapabilityGuard:
    @staticmethod
    def check(algo, capability: ModelCapability) -> None:
        """Calls algo.validate_capability(). Raises ValueError at run startup if incompatible."""
        algo.validate_capability(capability)

    @staticmethod
    def describe(algo_name: str) -> set[str]:
        """Returns documented required capabilities for a known algorithm name."""
        return ALGORITHM_CAPABILITY_MATRIX.get(algo_name, set())
