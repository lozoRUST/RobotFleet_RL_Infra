import json, dataclasses, time
from core.schemas.episode import EpisodeManifest, InterventionSegment
from core.schemas.frame import FrameRecord, ActionRecord, ObservationRef
from core.schemas.specs import ObservationSpec, ActionSpec, NormalizerSpec, ModelCapability
from core.schemas.checkpoint import CheckpointManifest
from core.schemas.events import EpisodeReadyEvent

def _asdict(obj):
    return dataclasses.asdict(obj)

def test_episode_manifest_roundtrip():
    seg = InterventionSegment(start_frame=0, end_frame=5, intervention_type="teleop_takeover",
                              operator_id="op1", reason="correction", quality="usable")
    ep = EpisodeManifest(
        episode_id="ep-001", run_id="run-001", actor_id="actor-001",
        robot_id="robot-001", robot_type="aloha", task_id="task-a",
        domain_id="sim", embodiment_id="aloha_v2",
        model_family="dummy_vla", model_adapter_version="0.1",
        algorithm_id="bc", policy_version="v1", checkpoint_id="ckpt-001",
        observation_spec_hash="abc123", action_spec_hash="def456",
        normalizer_spec_hash="ghi789",
        start_time_ns=int(time.time_ns()), end_time_ns=int(time.time_ns()),
        num_frames=10, control_hz=10.0, instruction="Pick up the cube",
        success=True, reward_summary={"total": 1.0},
        termination_reason="success",
        payload_uri="s3://bucket/ep-001/observations.zarr",
        metadata_uri="s3://bucket/ep-001/frame_metadata.parquet",
        reward_uri=None,
        intervention_segments=[seg],
        quality_flags={"motion_valid": True},
        payload_checksum=None,
        metadata_checksum=None,
        schema_version="1.0",
        policy_global_step=0,
        extras={}
    )
    d = _asdict(ep)
    assert d["episode_id"] == "ep-001"
    assert d["intervention_segments"][0]["start_frame"] == 0

def test_frame_record_fields():
    fr = FrameRecord(
        episode_id="ep-001", frame_idx=0, t_ns=123456,
        observation_ref=ObservationRef(episode_id="ep-001", frame_idx=0, uri="s3://x"),
        action=ActionRecord(values=[0.1]*7, action_source="policy"),
        reward=1.0, done=False,
        action_source="policy", intervention=False,
        success_signal=None, logprob=None, value=None, entropy=None,
        policy_trace={}, extras={}
    )
    assert fr.frame_idx == 0
    assert fr.logprob is None

def test_observation_spec_hash_stable():
    from core.validation.schema_validator import spec_hash
    spec = ObservationSpec(
        image_keys=["base_0_rgb"], image_size={"base_0_rgb": (224, 224)},
        image_encoding="rgb_uint8", proprio_keys=["state"], proprio_dim=7,
        language_key="prompt", num_images_in_input=1,
        camera_semantics={"base_0_rgb": "third_person"}
    )
    h1 = spec_hash(spec)
    h2 = spec_hash(spec)
    assert h1 == h2
    assert len(h1) == 64  # sha256 hex

def test_model_capability_fields():
    cap = ModelCapability(
        supports_action_chunks=True, supports_continuous_actions=True,
        supports_discrete_action_tokens=False, supports_logprob=False,
        supports_value_head=False, supports_supervised_loss=True,
        supports_diffusion_or_flow_loss=False, supports_lora_export=False,
        supports_partial_weight_export=False, framework="torch"
    )
    assert cap.framework == "torch"
