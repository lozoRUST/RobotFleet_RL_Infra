import numpy as np
from core.schemas.specs import ObservationSpec, ActionSpec
from core.schemas.frame import ActionRecord
from adapters.models.dummy_vla.source_adapter import DummySourceAdapter
from adapters.models.dummy_vla.observation_codec import DummyObservationCodec
from adapters.models.dummy_vla.action_codec import DummyActionCodec
from adapters.models.dummy_vla.training_bridge import DummyTrainingBridge
from adapters.models.dummy_vla.checkpoint_codec import DummyCheckpointCodec

def test_dummy_source_adapter_capabilities():
    adapter = DummySourceAdapter()
    source = adapter.resolve_source({"checkpoint_uri": "/tmp/dummy"})
    cap = adapter.inspect_capabilities(source)
    assert cap.supports_supervised_loss is True
    assert cap.framework == "torch"

def test_dummy_observation_codec_spec():
    codec = DummyObservationCodec()
    spec = codec.observation_spec()
    assert isinstance(spec, ObservationSpec)
    assert "base_0_rgb" in spec.image_keys

def test_dummy_observation_encode_for_inference():
    codec = DummyObservationCodec()
    obs = {
        "base_0_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        "state": np.zeros(7),
        "prompt": "pick up cube",
    }
    encoded = codec.encode_for_inference(obs)
    assert "image" in encoded
    assert "state" in encoded

def test_dummy_action_codec_decode():
    codec = DummyActionCodec()
    # raw_output is (action_horizon, action_dim) array
    raw = np.random.randn(8, 7)
    record = codec.decode_model_output(raw)
    assert isinstance(record, ActionRecord)
    assert len(record.values) == 7 * 8  # flattened chunk

def test_dummy_action_codec_spec():
    codec = DummyActionCodec()
    spec = codec.action_spec()
    assert isinstance(spec, ActionSpec)
    assert spec.action_horizon == 8

def test_dummy_training_bridge_build():
    bridge = DummyTrainingBridge()
    from core.contracts.model_source_adapter import ModelSourceRef
    source = ModelSourceRef("dummy_vla", "/tmp", "dummy", "none", {})
    handle = bridge.build_trainable_model(source, {})
    assert handle is not None

def test_dummy_checkpoint_codec_export_import(tmp_path):
    bridge = DummyTrainingBridge()
    from core.contracts.model_source_adapter import ModelSourceRef
    source = ModelSourceRef("dummy_vla", "/tmp", "dummy", "none", {})
    handle = bridge.build_trainable_model(source, {})
    codec = DummyCheckpointCodec()
    artifact = codec.export_for_actor(handle, {"checkpoint_store_uri": str(tmp_path)})
    assert artifact.model_family == "dummy_vla"
    report = codec.verify_compatibility(
        artifact,
        DummyActionCodec().action_spec(),
        DummyObservationCodec().observation_spec()
    )
    assert report.compatible is True
