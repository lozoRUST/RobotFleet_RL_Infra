from __future__ import annotations
import dataclasses

@dataclasses.dataclass
class EpisodeReadyEvent:
    episode_id: str
    run_id: str
    task_id: str
    actor_id: str
    checkpoint_id: str
    policy_version: str
    num_frames: int
    manifest_uri: str
    success: bool | None
    manifest_checksum: str
    payload_checksum: str | None
    schema_version: str

@dataclasses.dataclass
class CheckpointCandidateReadyEvent:
    checkpoint_id: str
    run_id: str
    global_step: int
    artifact_uri: str
    model_family: str

@dataclasses.dataclass
class CheckpointStableReadyEvent:
    checkpoint_id: str
    run_id: str
    artifact_uri: str

@dataclasses.dataclass
class EpisodeValidatedEvent:
    episode_id: str
    run_id: str

@dataclasses.dataclass
class EpisodeRejectedEvent:
    episode_id: str
    run_id: str
    reason: str
