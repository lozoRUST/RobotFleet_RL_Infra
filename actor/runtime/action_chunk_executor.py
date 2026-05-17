from __future__ import annotations
import numpy as np

class ActionChunkExecutor:
    """Manages an action chunk buffer. Returns next action per control tick."""

    def __init__(self, action_horizon: int, action_dim: int, requery_at_step: int):
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.requery_at_step = requery_at_step
        self._chunk: np.ndarray | None = None
        self._checkpoint_id: str | None = None
        self._step: int = 0

    def set_chunk(self, chunk: np.ndarray, checkpoint_id: str) -> None:
        assert chunk.shape == (self.action_horizon, self.action_dim), \
            f"Expected ({self.action_horizon}, {self.action_dim}), got {chunk.shape}"
        self._chunk = chunk.copy()
        self._checkpoint_id = checkpoint_id
        self._step = 0

    def next_action(self, t_ns: int) -> np.ndarray:
        if self._chunk is None:
            raise RuntimeError("No chunk loaded. Call set_chunk first.")
        if self._step >= self.action_horizon:
            raise RuntimeError(
                f"Action chunk exhausted at step {self._step} "
                f"(horizon={self.action_horizon}). Requery policy before continuing."
            )
        action = self._chunk[self._step].copy()
        self._step += 1
        return action

    def should_requery_policy(self) -> bool:
        return (
            self._chunk is None
            or self._step >= self.requery_at_step
            or self._step >= self.action_horizon
        )

    def flush_on_intervention(self) -> None:
        self._chunk = None
        self._step = 0
        self._checkpoint_id = None
