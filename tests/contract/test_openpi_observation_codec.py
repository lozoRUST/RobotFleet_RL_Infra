import numpy as np
import pytest
from core.schemas.specs import ObservationSpec
from adapters.models.openpi.observation_codec import OpenPIObservationCodec


def test_observation_spec_has_correct_keys():
    codec = OpenPIObservationCodec()
    spec = codec.observation_spec()
    assert isinstance(spec, ObservationSpec)
    assert "base_0_rgb" in spec.image_keys
    assert "left_wrist_0_rgb" in spec.image_keys
    assert spec.proprio_dim == 8


def test_encode_for_inference_returns_expected_keys():
    codec = OpenPIObservationCodec()
    obs = {
        "base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "left_wrist_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "state": np.zeros(8, dtype=np.float32),
        "prompt": "pick up the block",
    }
    encoded = codec.encode_for_inference(obs)
    # LiberoInputs returns keys: state, image, image_mask, prompt
    assert "state" in encoded
    assert "image" in encoded
    assert "prompt" in encoded


def test_encode_for_inference_image_shape():
    codec = OpenPIObservationCodec()
    obs = {
        "base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "left_wrist_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "state": np.zeros(8, dtype=np.float32),
        "prompt": "pick",
    }
    encoded = codec.encode_for_inference(obs)
    # image should be a nested dict with base_0_rgb key
    img_dict = encoded["image"]
    assert "base_0_rgb" in img_dict
    assert img_dict["base_0_rgb"].shape == (224, 224, 3)


def test_encode_for_inference_missing_wrist_uses_zeros():
    codec = OpenPIObservationCodec()
    obs = {
        "base_0_rgb": np.ones((224, 224, 3), dtype=np.uint8) * 128,
        "state": np.zeros(8, dtype=np.float32),
        "prompt": "pick",
    }
    # Should not raise -- uses zeros for missing wrist image
    encoded = codec.encode_for_inference(obs)
    assert encoded is not None


def test_encode_for_training_returns_dict():
    codec = OpenPIObservationCodec()
    frames = [{"obs": "dummy"}]
    result = codec.encode_for_training(frames)
    assert isinstance(result, dict)


def test_validate_observation_no_raise():
    codec = OpenPIObservationCodec()
    obs = {
        "base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "left_wrist_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "state": np.zeros(8),
    }
    codec.validate_observation(obs)  # should not raise


def test_validate_observation_raises_for_missing_image():
    """validate_observation should raise ValueError when required keys are missing."""
    codec = OpenPIObservationCodec()
    obs = {"state": np.zeros(8)}  # missing base_0_rgb and left_wrist_0_rgb
    with pytest.raises(ValueError, match="Missing required observation key"):
        codec.validate_observation(obs)


def test_validate_observation_raises_for_missing_state():
    """validate_observation should raise ValueError when state key is missing."""
    codec = OpenPIObservationCodec()
    obs = {
        "base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "left_wrist_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
    }
    with pytest.raises(ValueError, match="Missing required observation key.*state"):
        codec.validate_observation(obs)
