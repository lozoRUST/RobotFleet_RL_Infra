from __future__ import annotations
import numpy as np
from PIL import Image
from core.schemas.specs import ObservationSpec

_ZERO_IMAGE = np.zeros((224, 224, 3), dtype=np.uint8)
_RESIZE_SIZE = 224


def _resize_image(image: np.ndarray, size: int = _RESIZE_SIZE) -> np.ndarray:
    """Resize image to (size, size, 3). Uses PIL if needed."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.shape[:2] == (size, size):
        return arr
    img = Image.fromarray(arr)
    img = img.resize((size, size), Image.BILINEAR)
    return np.array(img, dtype=np.uint8)


class OpenVLAOFTObservationCodec:
    """Observation codec for OpenVLA-OFT models.

    Supports num_images_in_input = 1, 2, or 3.
    Maps observation keys to the dict format expected by get_vla_action:
      full_image (third_person), wrist_image (left_wrist), state, task_description.
    """

    def __init__(self, num_images_in_input: int = 1, resize_size: int = 224,
                 proprio_dim: int = 8):
        self._num_images = num_images_in_input
        self._resize_size = resize_size
        self._proprio_dim = proprio_dim

    def observation_spec(self) -> ObservationSpec:
        image_keys = ["base_0_rgb"]
        camera_semantics = {"base_0_rgb": "third_person"}
        if self._num_images >= 2:
            image_keys.append("left_wrist_0_rgb")
            camera_semantics["left_wrist_0_rgb"] = "left_wrist"
        if self._num_images >= 3:
            image_keys.append("right_wrist_0_rgb")
            camera_semantics["right_wrist_0_rgb"] = "right_wrist"
        return ObservationSpec(
            image_keys=image_keys,
            image_size={k: (self._resize_size, self._resize_size) for k in image_keys},
            image_encoding="rgb_uint8",
            proprio_keys=["state"],
            proprio_dim=self._proprio_dim,
            language_key="prompt",
            num_images_in_input=self._num_images,
            camera_semantics=camera_semantics,
        )

    def encode_for_inference(self, obs: dict) -> dict:
        """Convert raw obs to format expected by get_vla_action."""
        spec = self.observation_spec()
        role_to_key = {v: k for k, v in spec.camera_semantics.items()}

        tp_key = role_to_key.get("third_person")
        lw_key = role_to_key.get("left_wrist")
        rw_key = role_to_key.get("right_wrist")

        full_image = _resize_image(obs.get(tp_key, _ZERO_IMAGE), self._resize_size) if tp_key else _ZERO_IMAGE
        wrist_image = _resize_image(obs.get(lw_key, _ZERO_IMAGE), self._resize_size) if lw_key else _ZERO_IMAGE
        right_wrist_image = _resize_image(obs.get(rw_key, _ZERO_IMAGE), self._resize_size) if rw_key else _ZERO_IMAGE

        state = np.asarray(obs.get("state", np.zeros(self._proprio_dim)), dtype=np.float32)
        task_description = obs.get(spec.language_key, "")

        result = {
            "full_image": full_image,
            "state": state,
            "task_description": task_description,
        }
        if self._num_images >= 2:
            result["wrist_image"] = wrist_image
        if self._num_images >= 3:
            result["right_wrist_image"] = right_wrist_image
        return result

    def encode_for_training(self, frames: list) -> dict:
        return {"frames": frames}

    def validate_observation(self, obs: dict) -> None:
        pass
