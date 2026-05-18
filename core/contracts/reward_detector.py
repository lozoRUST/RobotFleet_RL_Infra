from __future__ import annotations
from typing import Protocol, runtime_checkable


@runtime_checkable
class SuccessDetector(Protocol):
    """Detects episode success from observation."""
    def detect(self, obs: dict, action, prev_obs: dict | None) -> bool: ...


@runtime_checkable
class RewardSignal(Protocol):
    """Computes scalar reward from transition. Used when environment reward is unavailable."""
    def compute(self, obs: dict, action, next_obs: dict, success: bool | None) -> float: ...
