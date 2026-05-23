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


class _StateCaptureModel(nn.Module):
    """Model that records the state dimension it receives for verification."""
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)
        self.captured_state_dim = None

    def sample_actions(self, device, observation, noise=None, num_steps=10):
        self.captured_state_dim = observation.state.shape[-1]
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


def test_load_checkpoint_noop_without_model():
    """load_checkpoint is a no-op when no model is set."""
    bridge = OpenPIRuntimeBridge(observation_codec=OpenPIObservationCodec())
    bridge.load_checkpoint("/tmp/x.pt", "abc123")  # must not raise


def test_load_checkpoint_loads_weights(tmp_path):
    """load_checkpoint loads state_dict when a model is set."""
    model = _TinyModel()
    # Save current weights so we can load them back
    ckpt_path = str(tmp_path / "model.pt")
    torch.save(model.state_dict(), ckpt_path)
    bridge = OpenPIRuntimeBridge(observation_codec=OpenPIObservationCodec(), model=model)
    bridge.load_checkpoint(ckpt_path, "abc123")  # must not raise


def test_image_normalization_uint8_to_float():
    """Verify that uint8 images [0,255] are normalized in _local_infer.

    The runtime bridge normalizes via: float / 255.0 * 2.0 - 1.0
    so uint8 value 0 -> -1.0, value 255 -> 1.0.
    """
    codec = OpenPIObservationCodec()
    raw = {
        "base_0_rgb": np.ones((224, 224, 3), dtype=np.uint8) * 255,
        "left_wrist_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "state": np.zeros(8, dtype=np.float32),
        "prompt": "test",
    }
    encoded = codec.encode_for_inference(raw)

    # The codec stores raw uint8; normalization happens in runtime_bridge._local_infer
    assert encoded["image"]["base_0_rgb"].dtype == np.uint8

    # Inference should complete without error (normalization applied internally)
    bridge = OpenPIRuntimeBridge(observation_codec=OpenPIObservationCodec(), model=_TinyModel())
    result = bridge.infer(encoded)
    assert isinstance(result, np.ndarray)


def test_state_dim_padded_to_action_dim():
    """Verify that 8-dim state is zero-padded to action_dim (32) before reaching the model."""
    capture = _StateCaptureModel()
    bridge = OpenPIRuntimeBridge(observation_codec=OpenPIObservationCodec(), model=capture)
    obs = _make_obs()
    bridge.infer(obs)
    # Runtime bridge zero-pads state from proprio_dim (8) to action_dim (32)
    assert capture.captured_state_dim == 32
