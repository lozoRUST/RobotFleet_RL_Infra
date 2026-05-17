from __future__ import annotations
import json
import os
from typing import Iterator

import numpy as np


class OpenPIDataBridge:
    """Data bridge for OpenPI (pi0) models using LeRobot-compatible format.

    materialize_dataset creates data/ and meta/ directories in output_uri.
    build_training_batch/iterator yields LiberoInputs-compatible dicts.
    """

    def supports_streaming(self) -> bool:
        """LeRobot format supports streaming."""
        return True

    def build_training_batch(self, sample_specs: list, replay_store) -> dict:
        """Return LiberoInputs-compatible batch dict with synthetic data.

        Args:
            sample_specs: List of SampleSpec objects
            replay_store: Replay store (unused for M0/M2 synthetic data)

        Returns:
            Dict with LiberoInputs-compatible keys
        """
        batch_size = sample_specs[0].batch_size if sample_specs else 4
        return {
            "observation/image": np.zeros((batch_size, 224, 224, 3), dtype=np.uint8),
            "observation/wrist_image": np.zeros((batch_size, 224, 224, 3), dtype=np.uint8),
            "observation/state": np.zeros((batch_size, 8), dtype=np.float32),
            "prompt": ["pick up block"] * batch_size,
            "action": np.zeros((batch_size, 16, 32), dtype=np.float32),
        }

    def build_training_iterator(self, sample_specs: list, replay_store) -> Iterator[dict]:
        """Yield training batches continuously.

        Args:
            sample_specs: List of SampleSpec objects
            replay_store: Replay store (unused for M0/M2 synthetic data)

        Yields:
            Dicts with LiberoInputs-compatible keys
        """
        while True:
            yield self.build_training_batch(sample_specs, replay_store)

    def materialize_dataset(
        self, episode_manifests: list, output_uri: str, target_format: str
    ) -> str:
        """Create LeRobot-compatible dataset structure at output_uri.

        Creates data/ and meta/ subdirectories with episode metadata.

        Args:
            episode_manifests: List of EpisodeManifest objects
            output_uri: Path to output dataset directory
            target_format: Target format (e.g., "lerobot")

        Returns:
            The output_uri path
        """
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
            "fps": 10,
        }
        with open(os.path.join(meta_dir, "info.json"), "w") as f:
            json.dump(info, f, indent=2)

        return output_uri
