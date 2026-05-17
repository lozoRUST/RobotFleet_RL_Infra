from __future__ import annotations
import numpy as np
from typing import Iterator

class DummyDataBridge:
    """Generates synthetic batches for M0 smoke testing."""

    def supports_streaming(self) -> bool:
        return True

    def build_training_batch(self, sample_specs: list, replay_store) -> dict:
        batch_size = sample_specs[0].batch_size if sample_specs else 4
        return {
            "state": np.zeros((batch_size, 7), dtype=np.float32),
            "action": np.random.randn(batch_size, 7).astype(np.float32),
        }

    def build_training_iterator(self, sample_specs: list, replay_store) -> Iterator[dict]:
        while True:
            yield self.build_training_batch(sample_specs, replay_store)

    def materialize_dataset(self, episode_manifests, output_uri, target_format):
        return output_uri
