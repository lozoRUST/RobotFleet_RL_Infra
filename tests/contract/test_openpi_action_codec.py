import numpy as np
import pytest
from core.schemas.specs import ActionSpec
from core.schemas.frame import ActionRecord
from adapters.models.openpi.action_codec import OpenPIActionCodec


def test_action_spec_defaults():
    codec = OpenPIActionCodec()
    spec = codec.action_spec()
    assert isinstance(spec, ActionSpec)
    assert spec.action_horizon == 16
    assert spec.action_dim == 32


def test_action_spec_custom():
    codec = OpenPIActionCodec(action_horizon=8, action_dim=14)
    spec = codec.action_spec()
    assert spec.action_horizon == 8
    assert spec.action_dim == 14


def test_decode_model_output_flattens_chunk():
    codec = OpenPIActionCodec()  # horizon=16, dim=32
    raw = {"actions": np.random.randn(16, 32).astype(np.float32)}
    record = codec.decode_model_output(raw)
    assert isinstance(record, ActionRecord)
    assert len(record.values) == 16 * 32  # 512
    assert record.action_source == "policy"


def test_decode_accepts_numpy_array_directly():
    codec = OpenPIActionCodec()
    raw = np.random.randn(16, 32).astype(np.float32)
    record = codec.decode_model_output(raw)
    assert len(record.values) == 16 * 32


def test_encode_training_action_roundtrip():
    codec = OpenPIActionCodec()
    original = np.random.randn(16, 32).astype(np.float32)
    record = ActionRecord(values=original.flatten().tolist(), action_source="policy")
    encoded = codec.encode_training_action(record)
    assert encoded.shape == (16, 32)
    np.testing.assert_allclose(encoded, original, atol=1e-5)


def test_split_or_buffer_chunk():
    codec = OpenPIActionCodec()
    values = np.arange(16 * 32, dtype=float).reshape(16, 32).flatten().tolist()
    action = ActionRecord(values=values, action_source="policy")
    step0 = codec.split_or_buffer_chunk(action, control_step=0)
    step1 = codec.split_or_buffer_chunk(action, control_step=1)
    step16 = codec.split_or_buffer_chunk(action, control_step=16)  # wraps to 0
    assert step0.shape == (32,)
    assert step0[0] == 0.0
    assert step1[0] == 32.0
    np.testing.assert_array_equal(step16, step0)
