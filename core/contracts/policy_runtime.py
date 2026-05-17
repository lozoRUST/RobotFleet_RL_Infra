from __future__ import annotations
import numpy as np
from typing import Protocol, runtime_checkable

@runtime_checkable
class PolicyRuntime(Protocol):
    def infer(self, obs: dict) -> np.ndarray:
        """Returns action chunk of shape (action_horizon, action_dim)."""
        ...
    def load_checkpoint(self, artifact_uri: str, checksum: str) -> None: ...
    def is_ready(self) -> bool: ...
