from __future__ import annotations
import dataclasses
import numpy as np
from core.schemas.rl_transition import RLTransition


def compute_nstep_return(
    rewards: list[float], dones: list[bool], discount: float, n: int
) -> tuple[float, bool]:
    """Computes n-step discounted return and whether episode ended within n steps."""
    G = 0.0
    for i, (r, d) in enumerate(zip(rewards[:n], dones[:n])):
        G += (discount ** i) * r
        if d:
            return G, True
    return G, dones[n - 1] if len(dones) >= n else True


class NStepReturnBuffer:
    """Wraps a sequence of RLTransitions and emits n-step corrected versions."""
    def __init__(self, n: int, discount: float):
        self.n = n
        self.discount = discount

    def apply(self, transitions: list[RLTransition]) -> list[RLTransition]:
        if self.n == 1:
            return transitions
        result = []
        for i, t in enumerate(transitions):
            future = transitions[i: i + self.n]
            rewards = [f.reward for f in future]
            dones = [f.done for f in future]
            G, terminal = compute_nstep_return(rewards, dones, self.discount, self.n)
            if terminal and True in dones:
                next_t = future[dones.index(True)]
            else:
                next_t = future[-1]
            result.append(dataclasses.replace(t, reward=G, done=terminal,
                                               next_obs=next_t.next_obs))
        return result
