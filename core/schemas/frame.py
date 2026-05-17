from __future__ import annotations
import dataclasses
from typing import Any, Literal

@dataclasses.dataclass
class ObservationRef:
    episode_id: str
    frame_idx: int
    uri: str

@dataclasses.dataclass
class ActionRecord:
    values: list[float]          # single-step action for this control tick
    action_source: Literal["policy", "human", "script", "safety_override"]
    action_type: Literal[
        "joint_position", "joint_velocity", "eef_delta",
        "absolute_eef_pose", "continuous_chunk", "discrete_tokens"
    ] = "continuous_chunk"
    action_dim: int = 7
    action_horizon: int = 1      # 1 = single step stored; >1 = chunk stored in policy_trace
    control_hz: float = 10.0
    normalized: bool = False
    normalization_key: str | None = None
    gripper_dim: int | None = None

@dataclasses.dataclass
class FrameRecord:
    episode_id: str
    frame_idx: int
    t_ns: int
    observation_ref: ObservationRef
    action: ActionRecord
    reward: float | None
    done: bool
    action_source: Literal["policy", "human", "script", "safety_override"]
    intervention: bool
    success_signal: bool | None
    logprob: float | None
    value: float | None
    entropy: float | None
    policy_trace: dict[str, Any]
    extras: dict[str, Any]
