from __future__ import annotations
import os
import numpy as np
from typing import Iterator


def _bytes_feature(value: bytes):
    import tensorflow as tf
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _int64_feature(value: int):
    import tensorflow as tf
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


class OpenVLAOFTDataBridge:
    """Data bridge for OpenVLA-OFT models using RLDS-compatible TFRecord format.

    materialize_dataset writes one TFRecord shard containing all episodes.
    build_training_batch/iterator yields synthetic data for M3 smoke testing.
    """

    def supports_streaming(self) -> bool:
        return True

    def build_training_batch(self, sample_specs: list, replay_store) -> dict:
        """Return synthetic batch compatible with vla-scripts/finetune.py keys."""
        batch_size = sample_specs[0].batch_size if sample_specs else 2
        return {
            "pixel_values": np.zeros((batch_size, 3, 224, 224), dtype=np.float32),
            "input_ids": np.zeros((batch_size, 512), dtype=np.int64),
            "labels": np.zeros((batch_size, 8, 7), dtype=np.float32),
            "proprio": np.zeros((batch_size, 8), dtype=np.float32),
        }

    def build_training_iterator(self, sample_specs: list, replay_store) -> Iterator[dict]:
        while True:
            yield self.build_training_batch(sample_specs, replay_store)

    def materialize_dataset(self, episode_manifests: list, output_uri: str,
                            target_format: str) -> str:
        """Write RLDS-compatible TFRecord shard to output_uri."""
        import tensorflow as tf
        os.makedirs(output_uri, exist_ok=True)
        shard_path = os.path.join(output_uri, "episodes.tfrecord")

        with tf.io.TFRecordWriter(shard_path) as writer:
            for manifest in episode_manifests:
                feature = {
                    "episode_id": _bytes_feature(manifest.episode_id.encode()),
                    "task_id": _bytes_feature(manifest.task_id.encode()),
                    "instruction": _bytes_feature(manifest.instruction.encode()),
                    "num_frames": _int64_feature(manifest.num_frames),
                }
                example = tf.train.Example(
                    features=tf.train.Features(feature=feature)
                )
                writer.write(example.SerializeToString())

        return output_uri
