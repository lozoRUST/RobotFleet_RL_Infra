import numpy as np
from core.schemas.specs import ObservationSpec
from adapters.models.openvla_oft.observation_codec import OpenVLAOFTObservationCodec


def test_observation_spec_single_image():
    codec = OpenVLAOFTObservationCodec(num_images_in_input=1)
    spec = codec.observation_spec()
    assert isinstance(spec, ObservationSpec)
    assert spec.num_images_in_input == 1
    assert "base_0_rgb" in spec.image_keys


def test_observation_spec_two_images():
    codec = OpenVLAOFTObservationCodec(num_images_in_input=2)
    spec = codec.observation_spec()
    assert spec.num_images_in_input == 2
    assert "left_wrist_0_rgb" in spec.image_keys


def test_encode_for_inference_single_image():
    codec = OpenVLAOFTObservationCodec(num_images_in_input=1)
    obs = {
        "base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "state": np.zeros(8, dtype=np.float32),
        "prompt": "pick up block",
    }
    encoded = codec.encode_for_inference(obs)
    assert "full_image" in encoded
    assert "state" in encoded
    assert "task_description" in encoded
    assert encoded["full_image"].shape == (224, 224, 3)


def test_encode_for_inference_two_images():
    codec = OpenVLAOFTObservationCodec(num_images_in_input=2)
    obs = {
        "base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "left_wrist_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "state": np.zeros(8, dtype=np.float32),
        "prompt": "pick",
    }
    encoded = codec.encode_for_inference(obs)
    assert "full_image" in encoded
    assert "wrist_image" in encoded


def test_encode_for_inference_missing_wrist_uses_zeros():
    codec = OpenVLAOFTObservationCodec(num_images_in_input=2)
    obs = {
        "base_0_rgb": np.ones((224, 224, 3), dtype=np.uint8),
        "state": np.zeros(8, dtype=np.float32),
        "prompt": "pick",
    }
    encoded = codec.encode_for_inference(obs)  # should not raise
    assert "full_image" in encoded
    assert "wrist_image" in encoded  # zeros


def test_encode_for_training_returns_dict():
    codec = OpenVLAOFTObservationCodec(num_images_in_input=1)
    result = codec.encode_for_training([{"dummy": 1}])
    assert isinstance(result, dict)


def test_validate_observation_no_raise():
    codec = OpenVLAOFTObservationCodec(num_images_in_input=1)
    codec.validate_observation({"base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8)})
