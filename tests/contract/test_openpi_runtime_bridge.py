from unittest.mock import MagicMock
import numpy as np
import pytest
import torch
import torch.nn as nn

from adapters.models.openpi.runtime_bridge import OpenPIRuntimeBridge
from adapters.models.openpi.observation_codec import OpenPIObservationCodec


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)  # needs at least one param for device detection

    def sample_actions(self, device, observation, noise=None, num_steps=10):
        B = observation.state.shape[0]
        return torch.zeros(B, 16, 7)


def _make_obs():
    codec = OpenPIObservationCodec()
    raw = {
        "base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "left_wrist_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "state": np.zeros(8, dtype=np.float32),
        "prompt": "pick up the block",
    }
    return codec.encode_for_inference(raw)


def test_local_mode_is_ready_when_model_set():
    bridge = OpenPIRuntimeBridge(observation_codec=OpenPIObservationCodec(), model=_TinyModel())
    assert bridge.is_ready()


def test_local_mode_not_ready_when_no_model_no_client():
    bridge = OpenPIRuntimeBridge(observation_codec=OpenPIObservationCodec())
    assert not bridge.is_ready()


def test_local_infer_returns_numpy_array():
    bridge = OpenPIRuntimeBridge(observation_codec=OpenPIObservationCodec(), model=_TinyModel())
    obs = _make_obs()
    result = bridge.infer(obs)
    assert isinstance(result, np.ndarray)
    assert result.shape == (16, 7)


def test_websocket_mode_calls_client():
    mock_client = MagicMock()
    mock_client.infer.return_value = {"actions": np.zeros((16, 7))}
    bridge = OpenPIRuntimeBridge(observation_codec=OpenPIObservationCodec(), client=mock_client)
    obs = _make_obs()
    result = bridge.infer(obs)
    mock_client.infer.assert_called_once()
    assert isinstance(result, np.ndarray)


def test_infer_raises_when_not_ready():
    bridge = OpenPIRuntimeBridge(observation_codec=OpenPIObservationCodec())
    with pytest.raises(RuntimeError, match="not ready"):
        bridge.infer(_make_obs())


def test_load_checkpoint_noop():
    bridge = OpenPIRuntimeBridge(observation_codec=OpenPIObservationCodec(), model=_TinyModel())
    bridge.load_checkpoint("/tmp/x.pt", "abc123")  # must not raise
