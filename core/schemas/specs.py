from __future__ import annotations
import dataclasses
from typing import Literal

@dataclasses.dataclass
class ObservationSpec:
    image_keys: list[str]
    image_size: dict[str, tuple[int, int]]
    image_encoding: Literal["rgb_uint8", "jpeg", "png"]
    proprio_keys: list[str]
    proprio_dim: int
    language_key: str
    num_images_in_input: int | None
    camera_semantics: dict[str, Literal["third_person", "left_wrist", "right_wrist", "head"]]

@dataclasses.dataclass
class ActionSpec:
    action_type: Literal["joint_position", "joint_velocity", "eef_delta",
                         "absolute_eef_pose", "continuous_chunk", "discrete_tokens"]
    action_dim: int
    action_horizon: int
    control_hz: float
    normalized: bool
    normalization_key: str | None
    gripper_dim: int | None

@dataclasses.dataclass
class NormalizerSpec:
    source: Literal["official_repo", "checkpoint_asset", "infra_computed"]
    asset_uri: str
    asset_id: str | None
    unnorm_key: str | None
    stats_hash: str

@dataclasses.dataclass
class ModelCapability:
    # Core capabilities
    supports_action_chunks: bool = False
    supports_continuous_actions: bool = False
    supports_discrete_action_tokens: bool = False
    supports_logprob: bool = False
    supports_value_head: bool = False
    supports_supervised_loss: bool = False
    supports_diffusion_or_flow_loss: bool = False
    supports_lora_export: bool = False
    supports_partial_weight_export: bool = False
    framework: Literal["torch", "jax", "hybrid", "remote"] = "torch"
    # RL-specific capabilities (defaults False — set True in adapters that support them)
    supports_q_value_head: bool = False
    supports_distributional_value: bool = False
    supports_iql_value_decomposition: bool = False
    supports_on_policy_logprob: bool = False
