import numpy as np
import pytest
from unittest.mock import MagicMock
from adapters.models.openpi.runtime_bridge import OpenPIRuntimeBridge
from adapters.models.openpi.observation_codec import OpenPIObservationCodec


def _make_mock_client(action_horizon=16, action_dim=32):
    client = MagicMock()
    client.infer.return_value = {"actions": np.random.randn(action_horizon, action_dim).astype(np.float32)}
    client.get_server_metadata.return_value = {"action_horizon": action_horizon, "action_dim": action_dim}
    return client


def test_is_ready_with_client():
    codec = OpenPIObservationCodec()
    client = _make_mock_client()
    bridge = OpenPIRuntimeBridge(observation_codec=codec, client=client)
    assert bridge.is_ready() is True


def test_is_ready_without_client():
    codec = OpenPIObservationCodec()
    bridge = OpenPIRuntimeBridge(observation_codec=codec, client=None)
    assert bridge.is_ready() is False


def test_infer_calls_client_and_returns_array():
    codec = OpenPIObservationCodec()
    client = _make_mock_client(action_horizon=16, action_dim=32)
    bridge = OpenPIRuntimeBridge(observation_codec=codec, client=client)
    obs = {
        "base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "state": np.zeros(8, dtype=np.float32),
        "prompt": "pick up the cube",
    }
    result = bridge.infer(obs)
    assert result.shape == (16, 32)
    client.infer.assert_called_once()


def test_load_checkpoint_is_noop():
    codec = OpenPIObservationCodec()
    client = _make_mock_client()
    bridge = OpenPIRuntimeBridge(observation_codec=codec, client=client)
    # Should not raise
    bridge.load_checkpoint("/tmp/ckpt", "abc123")


def test_infer_raises_when_not_ready():
    codec = OpenPIObservationCodec()
    bridge = OpenPIRuntimeBridge(observation_codec=codec, client=None)
    with pytest.raises(RuntimeError, match="not ready"):
        bridge.infer({"state": np.zeros(8), "prompt": ""})
