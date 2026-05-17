from __future__ import annotations
import dataclasses
from typing import Literal

@dataclasses.dataclass
class CheckpointArtifact:
    checkpoint_id: str
    artifact_uri: str
    artifact_format: Literal["full_weights", "partial_weights", "lora_adapter",
                             "merged_weights", "component_bundle"]
    checksum: str
    model_family: str
    extras: dict

@dataclasses.dataclass
class CheckpointManifest:
    checkpoint_id: str
    run_id: str
    global_step: int
    parent_checkpoint_id: str | None
    model_family: str
    model_adapter_version: str
    algorithm_id: str
    official_repo_ref: str
    official_config_hash: str
    training_config_hash: str
    artifact_uri: str
    artifact_format: Literal["full_weights", "partial_weights", "lora_adapter",
                             "merged_weights", "component_bundle"]
    checksum: str
    observation_spec_hash: str
    action_spec_hash: str
    normalizer_spec_hash: str
    compatible_robot_types: list[str]
    compatible_embodiments: list[str]
    metrics: dict[str, float]
    rollout_status: Literal["candidate", "canary", "stable", "rejected"]
    created_at_ns: int
