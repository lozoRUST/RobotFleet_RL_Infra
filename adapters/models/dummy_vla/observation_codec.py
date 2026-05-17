from __future__ import annotations
import numpy as np
from core.contracts.observation_codec import ObservationCodec
from core.schemas.specs import ObservationSpec

class DummyObservationCodec:
    def observation_spec(self) -> ObservationSpec:
        return ObservationSpec(
            image_keys=["base_0_rgb"],
            image_size={"base_0_rgb": (224, 224)},
            image_encoding="rgb_uint8",
            proprio_keys=["state"],
            proprio_dim=7,
            language_key="prompt",
            num_images_in_input=1,
            camera_semantics={"base_0_rgb": "third_person"},
        )

    def encode_for_inference(self, obs: dict) -> dict:
        return {
            "image": {"base_0_rgb": np.asarray(obs.get("base_0_rgb", np.zeros((224, 224, 3), dtype=np.uint8)))},
            "state": np.asarray(obs.get("state", np.zeros(7))),
            "prompt": obs.get("prompt", ""),
        }

    def encode_for_training(self, frames: list) -> dict:
        return {"frames": frames}

    def validate_observation(self, obs: dict) -> None:
        pass
