from __future__ import annotations
import numpy as np
from typing import Any


class OpenPIRuntimeBridge:
    """PolicyRuntime bridge for OpenPI (pi0) remote inference.

    Wraps WebsocketClientPolicy. Client is injected (not created internally)
    so tests can mock it without starting a real server.
    """

    def __init__(self, observation_codec, client=None):
        self._observation_codec = observation_codec
        self._client = client

    def infer(self, obs: dict) -> np.ndarray:
        """Encode observation, call remote policy, return (horizon, dim) array."""
        if not self.is_ready():
            raise RuntimeError("OpenPIRuntimeBridge is not ready: no client connected")
        encoded = self._observation_codec.encode_for_inference(obs)
        response = self._client.infer(encoded)
        actions = np.asarray(response["actions"], dtype=np.float32)
        return actions

    def load_checkpoint(self, artifact_uri: str, checksum: str) -> None:
        """No-op: server manages its own checkpoint."""
        pass

    def is_ready(self) -> bool:
        return self._client is not None
