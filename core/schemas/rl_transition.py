from __future__ import annotations
import dataclasses
from typing import Any
import numpy as np


@dataclasses.dataclass
class RLTransition:
    """Single (s, a, r, s', done) transition for off-policy RL."""
    episode_id: str
    frame_idx: int
    obs: dict           # encoded observation dict (output of ObservationCodec)
    action: np.ndarray  # shape (action_dim,) — single-step action (NOT chunk)
    reward: float
    next_obs: dict
    done: bool
    discount: float     # γ, default 0.99; set to 0 on episode boundary
    policy_version: str
    extras: dict


@dataclasses.dataclass
class ReplayBatch:
    """Batched transitions ready for RL loss computation."""
    obs: dict           # batched observation tensors
    actions: Any        # shape (B, action_dim)
    rewards: Any        # shape (B,)
    next_obs: dict
    dones: Any          # shape (B,)
    discounts: Any      # shape (B,)
    policy_versions: list
    extras: dict
