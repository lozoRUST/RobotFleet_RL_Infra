from __future__ import annotations
from typing import Protocol, runtime_checkable
import numpy as np

@runtime_checkable
class OnPolicyRolloutBuffer(Protocol):
    """
    Collects complete rollouts from the CURRENT policy before each update.
    Distinct from the off-policy ReplayStore: no stale data allowed.
    Algorithms: PPO, GRPO.
    Constraint: max_policy_lag_steps = 0 (enforced by FreshnessFilter).
    """
    def add_rollout(self, obs: dict, action: np.ndarray,
                    reward: float, logprob: float, value: float, done: bool) -> None: ...
    def compute_advantages(self, gamma: float, gae_lambda: float) -> np.ndarray: ...
    def get_batch(self) -> dict: ...
    def clear(self) -> None: ...
