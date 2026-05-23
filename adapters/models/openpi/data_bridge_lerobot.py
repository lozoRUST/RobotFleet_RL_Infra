from __future__ import annotations
import json
import os
from typing import Iterator

import numpy as np

_DEFAULT_PROMPTS = [
    "pick up the red block",
    "place the cube in the bowl",
    "open the drawer",
    "push the button",
    "grasp the handle",
]


class OpenPIDataBridge:
    """Data bridge for OpenPI (pi0) models.

    Produces batches compatible with OpenPITrainingBridge (PI0Pytorch training).
    Synthetic data is used for M0/M2 smoke testing.
    """

    def __init__(self, action_dim: int = 32, action_horizon: int = 50, state_dim: int = 8):
        # state_dim is the native Libero proprio dimension (8).
        # Padding to action_dim (32) happens in training_bridge, not here.
        self._action_dim = action_dim
        self._action_horizon = action_horizon
        self._state_dim = state_dim

    def supports_streaming(self) -> bool:
        return True

    def build_training_batch(self, sample_specs: list, replay_store) -> dict:
        batch_size = sample_specs[0].batch_size if sample_specs else 4
        rng = np.random.default_rng()

        prompts = [
            _DEFAULT_PROMPTS[i % len(_DEFAULT_PROMPTS)] for i in range(batch_size)
        ]

        return {
            "observation/image": rng.integers(
                0, 256, (batch_size, 224, 224, 3), dtype=np.uint8
            ),
            "observation/wrist_image": rng.integers(
                0, 256, (batch_size, 224, 224, 3), dtype=np.uint8
            ),
            "observation/state": rng.standard_normal(
                (batch_size, self._state_dim)
            ).astype(np.float32),
            "prompt": prompts,
            "action": rng.standard_normal(
                (batch_size, self._action_horizon, self._action_dim)
            ).astype(np.float32),
        }

    def build_training_iterator(self, sample_specs: list, replay_store) -> Iterator[dict]:
        while True:
            yield self.build_training_batch(sample_specs, replay_store)

    def materialize_dataset(
        self, episode_manifests: list, output_uri: str, target_format: str
    ) -> str:
        data_dir = os.path.join(output_uri, "data")
        meta_dir = os.path.join(output_uri, "meta")
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(meta_dir, exist_ok=True)

        total_frames = sum(m.num_frames for m in episode_manifests)
        info = {
            "num_episodes": len(episode_manifests),
            "total_frames": total_frames,
            "format": target_format,
            "model_family": "openpi",
            "action_dim": self._action_dim,
            "action_horizon": self._action_horizon,
            "fps": 10,
        }
        with open(os.path.join(meta_dir, "info.json"), "w") as f:
            json.dump(info, f, indent=2)

        return output_uri
