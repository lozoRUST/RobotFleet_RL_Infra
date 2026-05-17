from __future__ import annotations
import dataclasses
from typing import Any, Literal

@dataclasses.dataclass
class InterventionSegment:
    start_frame: int
    end_frame: int
    intervention_type: Literal["teleop_takeover", "corrective_action", "reset", "verbal_label"]
    operator_id: str | None
    reason: str | None
    quality: Literal["usable", "partial", "discard"]

@dataclasses.dataclass
class EpisodeManifest:
    episode_id: str
    run_id: str
    actor_id: str
    robot_id: str
    robot_type: str
    task_id: str
    domain_id: str
    embodiment_id: str
    model_family: str
    model_adapter_version: str
    algorithm_id: str
    policy_version: str
    checkpoint_id: str
    observation_spec_hash: str
    action_spec_hash: str
    normalizer_spec_hash: str
    start_time_ns: int
    end_time_ns: int
    num_frames: int
    control_hz: float
    instruction: str
    success: bool | None
    reward_summary: dict[str, float] | None
    termination_reason: Literal["success", "failure", "timeout", "manual_stop", "safety_stop", "system_error"]
    payload_uri: str
    metadata_uri: str
    reward_uri: str | None
    intervention_segments: list[InterventionSegment]
    quality_flags: dict[str, bool]
    payload_checksum: str | None
    metadata_checksum: str | None
    schema_version: str
    policy_global_step: int
    extras: dict[str, Any]
