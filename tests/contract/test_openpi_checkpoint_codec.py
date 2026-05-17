import os, tarfile, pytest
from adapters.models.openpi.checkpoint_codec import OpenPICheckpointCodec, OpenPITrainableHandle
from adapters.models.openpi.observation_codec import OpenPIObservationCodec
from adapters.models.openpi.action_codec import OpenPIActionCodec
from core.schemas.checkpoint import CheckpointArtifact


def _make_handle():
    return OpenPITrainableHandle(params={"layer1": [1.0, 2.0, 3.0]}, global_step=0)


def test_export_creates_tarball(tmp_path):
    codec = OpenPICheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(handle, {"checkpoint_store_uri": str(tmp_path)})
    assert artifact.model_family == "openpi"
    assert artifact.artifact_uri.endswith(".tar.gz")
    assert os.path.isfile(artifact.artifact_uri)


def test_tarball_has_expected_structure(tmp_path):
    codec = OpenPICheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(handle, {"checkpoint_store_uri": str(tmp_path)})
    with tarfile.open(artifact.artifact_uri, "r:gz") as tar:
        names = tar.getnames()
    assert any("params.json" in n for n in names)


def test_import_roundtrip(tmp_path):
    codec = OpenPICheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(handle, {"checkpoint_store_uri": str(tmp_path)})
    from adapters.models.openpi.source_adapter import OpenPISourceAdapter
    source = OpenPISourceAdapter().resolve_source({"official_config_name": "pi0_libero", "checkpoint_uri": "/tmp", "asset_id": None, "backend": "jax"})
    restored = codec.import_for_training(artifact, source)
    assert isinstance(restored, OpenPITrainableHandle)
    assert restored.params == handle.params


def test_verify_compatibility_correct_family(tmp_path):
    codec = OpenPICheckpointCodec()
    handle = _make_handle()
    artifact = codec.export_for_actor(handle, {"checkpoint_store_uri": str(tmp_path)})
    report = codec.verify_compatibility(
        artifact,
        OpenPIActionCodec().action_spec(),
        OpenPIObservationCodec().observation_spec(),
    )
    assert report.compatible is True
    assert report.issues == []


def test_verify_compatibility_wrong_family(tmp_path):
    codec = OpenPICheckpointCodec()
    bad_artifact = CheckpointArtifact(
        checkpoint_id="x", artifact_uri="/tmp/x.tar.gz",
        artifact_format="full_weights", checksum="abc",
        model_family="dummy_vla", extras={}
    )
    report = codec.verify_compatibility(
        bad_artifact,
        OpenPIActionCodec().action_spec(),
        OpenPIObservationCodec().observation_spec(),
    )
    assert report.compatible is False
    assert len(report.issues) > 0
