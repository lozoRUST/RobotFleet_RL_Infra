import json, dataclasses, pytest
from core.schemas.events import EpisodeReadyEvent, EpisodeValidatedEvent, EpisodeRejectedEvent
from cloud.replay.object_store import LocalObjectStore
from cloud.replay.replay_index import ReplayIndex
from cloud.ingestion.episode_validator import EpisodeValidator

def _make_ready_event(store: LocalObjectStore, episode_id="ep-1", run_id="run-1",
                      task_id="task_a", num_frames=10, corrupt_checksum=False) -> EpisodeReadyEvent:
    """Helper: put a manifest in the store and build a matching EpisodeReadyEvent."""
    from core.schemas.episode import EpisodeManifest
    manifest = EpisodeManifest(
        episode_id=episode_id, run_id=run_id, actor_id="actor-1",
        robot_id="r1", robot_type="sim", task_id=task_id,
        domain_id="sim", embodiment_id="sim_v1", model_family="dummy_vla",
        model_adapter_version="0.1", algorithm_id="bc", policy_version="v1",
        checkpoint_id="ckpt-1", observation_spec_hash="x", action_spec_hash="y",
        normalizer_spec_hash="z", start_time_ns=0, end_time_ns=1,
        num_frames=num_frames, control_hz=10.0, instruction="test",
        success=True, reward_summary=None, termination_reason="success",
        payload_uri="/tmp/obs.zarr", metadata_uri="/tmp/meta.parquet",
        reward_uri=None, intervention_segments=[], quality_flags={},
        payload_checksum=None, metadata_checksum=None,
        schema_version="1.0", policy_global_step=0, extras={}
    )
    key = f"episodes/{run_id}/{task_id}/{episode_id}/manifest.json"
    payload = json.dumps(dataclasses.asdict(manifest), default=str).encode()
    store.put(key, payload)
    checksum = store.checksum(key)
    if corrupt_checksum:
        checksum = "bad" + checksum[3:]
    return EpisodeReadyEvent(
        episode_id=episode_id, run_id=run_id, task_id=task_id,
        actor_id="actor-1", checkpoint_id="ckpt-1", policy_version="v1",
        num_frames=num_frames, manifest_uri=key, success=True,
        manifest_checksum=checksum, payload_checksum=None, schema_version="1.0",
    )

def test_validator_accepts_valid_manifest(tmp_path):
    store = LocalObjectStore(str(tmp_path))
    event = _make_ready_event(store)
    validator = EpisodeValidator(store)
    result = validator.validate(event)
    assert isinstance(result, EpisodeValidatedEvent)
    assert result.episode_id == "ep-1"

def test_validator_rejects_bad_checksum(tmp_path):
    store = LocalObjectStore(str(tmp_path))
    event = _make_ready_event(store, corrupt_checksum=True)
    validator = EpisodeValidator(store)
    result = validator.validate(event)
    assert isinstance(result, EpisodeRejectedEvent)
    assert "checksum" in result.reason

def test_validator_rejects_missing_manifest(tmp_path):
    store = LocalObjectStore(str(tmp_path))
    validator = EpisodeValidator(store)
    event = EpisodeReadyEvent(
        episode_id="ep-x", run_id="run-x", task_id="task_a",
        actor_id="actor-1", checkpoint_id="ckpt-1", policy_version="v1",
        num_frames=5, manifest_uri="episodes/run-x/task_a/ep-x/manifest.json",
        success=None, manifest_checksum="abc", payload_checksum=None, schema_version="1.0",
    )
    result = validator.validate(event)
    assert isinstance(result, EpisodeRejectedEvent)
    assert "not found" in result.reason
