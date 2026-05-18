from __future__ import annotations
import math


class FreshnessFilter:
    """
    Off-policy (IQL/DR-DQL): max_policy_lag_steps=math.inf — all data allowed.
    On-policy (PPO/GRPO):    max_policy_lag_steps=0 — only current-policy data.
    BC/HG-DAgger:            max_policy_lag_steps=math.inf, allow_off_policy=True.
    """
    def __init__(self, max_policy_lag_steps: float, allow_off_policy: bool = True):
        self.max_lag = max_policy_lag_steps
        self.allow_off_policy = allow_off_policy

    def is_fresh(self, manifest, current_global_step: int) -> bool:
        if self.max_lag == math.inf:
            return True
        policy_step = getattr(manifest, "policy_global_step", None)
        if policy_step is None:
            return self.allow_off_policy
        return (current_global_step - policy_step) <= self.max_lag
