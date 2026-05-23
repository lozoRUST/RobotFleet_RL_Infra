"""Observation codec for OpenPI (pi0) models."""

from __future__ import annotations

import numpy as np

from core.schemas.specs import ObservationSpec

_ZERO_IMAGE = np.zeros((224, 224, 3), dtype=np.uint8)


class OpenPIObservationCodec:
    """Observation codec for OpenPI (pi0) models.

    Implements the LiberoInputs-compatible transform without requiring
    a JAX model_type at instantiation time.

    Note: State zero-padding to action_dim (32) happens in training_bridge
    and runtime_bridge, not here. The codec preserves the native proprio_dim.
    """

    def observation_spec(self) -> ObservationSpec:
        return ObservationSpec(
            image_keys=["base_0_rgb", "left_wrist_0_rgb"],
            image_size={"base_0_rgb": (224, 224), "left_wrist_0_rgb": (224, 224)},
            image_encoding="rgb_uint8",
            proprio_keys=["state"],
            proprio_dim=8,
            language_key="prompt",
            num_images_in_input=2,
            camera_semantics={
                "base_0_rgb": "third_person",
                "left_wrist_0_rgb": "left_wrist",
            },
        )

    def encode_for_inference(self, obs: dict) -> dict:
        """Convert raw observation dict to LiberoInputs-compatible format.

        Uses camera_semantics from spec to map keys dynamically.
        """
        spec = self.observation_spec()
        # Map camera role → image key
        role_to_key = {v: k for k, v in spec.camera_semantics.items()}

        third_person_key = role_to_key.get("third_person")
        left_wrist_key = role_to_key.get("left_wrist")

        base_image = (
            np.asarray(obs.get(third_person_key, _ZERO_IMAGE), dtype=np.uint8)
            if third_person_key
            else _ZERO_IMAGE
        )
        wrist_image = (
            np.asarray(obs.get(left_wrist_key, _ZERO_IMAGE), dtype=np.uint8)
            if left_wrist_key
            else _ZERO_IMAGE
        )

        state = np.asarray(
            obs.get("state", np.zeros(spec.proprio_dim)), dtype=np.float32
        )
        prompt = obs.get(spec.language_key, "")

        return {
            "state": state,
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.bool_(True),
                "left_wrist_0_rgb": np.bool_(True),
                "right_wrist_0_rgb": np.bool_(False),
            },
            "prompt": prompt,
        }

    def encode_for_training(self, frames: list) -> dict:
        return {"frames": frames}

    def validate_observation(self, obs: dict) -> None:
        """Validate that required observation keys exist with correct dimensions."""
        for key in ["base_0_rgb", "left_wrist_0_rgb"]:
            if key not in obs:
                raise ValueError(f"Missing required observation key: {key}")
        if "state" not in obs:
            raise ValueError("Missing required observation key: state")
