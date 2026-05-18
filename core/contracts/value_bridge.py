from __future__ import annotations
from typing import Any, Protocol, runtime_checkable
from core.contracts.training_bridge import TrainableHandle


@runtime_checkable
class ValueBridge(Protocol):
    """Adapter-side bridge for value function computation."""

    def compute_q_values(self, model: TrainableHandle, obs: dict, actions: Any) -> Any:
        """Returns Q(s, a), shape (B,) or (B, num_quantiles) for distributional."""
        ...

    def compute_v_values(self, model: TrainableHandle, obs: dict) -> Any:
        """Returns V(s) via expectile regression head, shape (B,). IQL-specific."""
        ...

    def compute_distributional_q(self, model: TrainableHandle, obs: dict, actions: Any) -> Any:
        """Returns distribution over Q(s, a). DR-DQL-specific. May raise NotImplementedError."""
        ...

    def compute_logprob(self, model: TrainableHandle, obs: dict, actions: Any) -> Any:
        """Returns log π(a|s), shape (B,). On-policy algorithms (PPO/GRPO) require this."""
        ...
