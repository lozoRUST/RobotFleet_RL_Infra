from __future__ import annotations
from typing import Iterator, Literal, Protocol, runtime_checkable

@runtime_checkable
class DataBridge(Protocol):
    """Converts RobotFleet replay store samples into model-ready training batches."""

    def supports_streaming(self) -> bool: ...

    def build_training_batch(
        self,
        sample_specs: list,
        replay_store,
    ) -> dict: ...

    def build_training_iterator(
        self,
        sample_specs: list,
        replay_store,
    ) -> Iterator[dict]: ...

    def materialize_dataset(
        self,
        episode_manifests: list,
        output_uri: str,
        target_format: Literal["lerobot", "rlds", "webdataset", "native_stream"],
    ) -> str: ...
