import numpy as np
import pytest
from core.schemas.specs import ActionSpec
from core.schemas.frame import ActionRecord
from adapters.models.openvla_oft.action_codec import OpenVLAOFTActionCodec


def test_action_spec_defaults():
    codec = OpenVLAOFTActionCodec()
    spec = codec.action_spec()
    assert isinstance(spec, ActionSpec)
    assert spec.action_dim == 7
    assert spec.action_horizon == 8


def test_action_spec_custom():
    codec = OpenVLAOFTActionCodec(action_dim=14, action_horizon=16)
    spec = codec.action_spec()
    assert spec.action_dim == 14
    assert spec.action_horizon == 16


def test_decode_l1_output_array():
    codec = OpenVLAOFTActionCodec(action_dim=7, action_horizon=8)
    raw = np.random.randn(8, 7).astype(np.float32)
    record = codec.decode_model_output(raw)
    assert isinstance(record, ActionRecord)
    assert len(record.values) == 8 * 7  # 56 flattened
    assert record.action_source == "policy"


def test_decode_accepts_dict():
    codec = OpenVLAOFTActionCodec(action_dim=7, action_horizon=8)
    raw = {"actions": np.random.randn(8, 7).astype(np.float32)}
    record = codec.decode_model_output(raw)
    assert len(record.values) == 56


def test_encode_training_action_roundtrip():
    codec = OpenVLAOFTActionCodec(action_dim=7, action_horizon=8)
    original = np.random.randn(8, 7).astype(np.float32)
    record = ActionRecord(values=original.flatten().tolist(), action_source="policy")
    encoded = codec.encode_training_action(record)
    assert encoded.shape == (8, 7)
    np.testing.assert_allclose(encoded, original, atol=1e-5)


def test_split_or_buffer_chunk_step_indexed():
    codec = OpenVLAOFTActionCodec(action_dim=7, action_horizon=8)
    values = np.arange(8 * 7, dtype=float).reshape(8, 7).flatten().tolist()
    record = ActionRecord(values=values, action_source="policy")
    step0 = codec.split_or_buffer_chunk(record, control_step=0)
    step1 = codec.split_or_buffer_chunk(record, control_step=1)
    step8 = codec.split_or_buffer_chunk(record, control_step=8)  # wraps to 0
    assert step0.shape == (7,)
    assert step0[0] == 0.0
    assert step1[0] == 7.0
    np.testing.assert_array_equal(step8, step0)


def test_split_respects_unnorm_key():
    # unnorm_key is stored but not applied in M3 (no real stats)
    codec = OpenVLAOFTActionCodec(action_dim=7, action_horizon=8, unnorm_key="libero_spatial")
    spec = codec.action_spec()
    assert spec.normalization_key == "libero_spatial"
