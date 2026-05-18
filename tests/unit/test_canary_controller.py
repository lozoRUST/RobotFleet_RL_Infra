import pytest
from cloud.distribution.canary_controller import CanaryController
from cloud.distribution.checkpoint_registry import CheckpointRegistry


def _make_registry_with_stable(tmp_path):
    """Create a registry with one stable checkpoint."""
    from core.schemas.checkpoint import CheckpointManifest
    import time
    registry = CheckpointRegistry()
    manifest = CheckpointManifest(
        checkpoint_id="ckpt-stable", run_id="run-1", global_step=100,
        parent_checkpoint_id=None, model_family="dummy_vla",
        model_adapter_version="0.1", algorithm_id="bc",
        official_repo_ref="none", official_config_hash="none", training_config_hash="none",
        artifact_uri=str(tmp_path / "ckpt.pkl"), artifact_format="full_weights",
        checksum="abc123", observation_spec_hash="x", action_spec_hash="y",
        normalizer_spec_hash="z", compatible_robot_types=["sim"],
        compatible_embodiments=["sim_v1"], metrics={}, rollout_status="stable",
        created_at_ns=int(time.time_ns()),
    )
    registry._registry["ckpt-stable"] = manifest
    registry._latest_stable = "ckpt-stable"
    return registry


def test_select_canary_actors_picks_fraction():
    ctrl = CanaryController()
    fleet = [f"actor-{i}" for i in range(10)]
    canary = ctrl.select_canary_actors(fleet, fraction=0.2)
    assert len(canary) == 2
    assert all(a in fleet for a in canary)


def test_select_canary_actors_min_one():
    ctrl = CanaryController()
    fleet = ["actor-0"]
    canary = ctrl.select_canary_actors(fleet, fraction=0.1)
    assert len(canary) == 1  # at least 1 even if fraction rounds to 0


def test_evaluate_canary_approve():
    ctrl = CanaryController()
    metrics = {"success_rate": 0.85, "episode_latency_ms": 200}
    thresholds = {"success_rate": 0.7, "episode_latency_ms": 500}
    result = ctrl.evaluate_canary(metrics, thresholds)
    assert result == "approve"


def test_evaluate_canary_reject_below_threshold():
    ctrl = CanaryController()
    metrics = {"success_rate": 0.5, "episode_latency_ms": 200}
    thresholds = {"success_rate": 0.7, "episode_latency_ms": 500}
    result = ctrl.evaluate_canary(metrics, thresholds)
    assert result == "reject"


def test_evaluate_canary_reject_latency_exceeded():
    ctrl = CanaryController()
    metrics = {"success_rate": 0.9, "episode_latency_ms": 600}
    thresholds = {"success_rate": 0.7, "episode_latency_ms": 500}
    result = ctrl.evaluate_canary(metrics, thresholds)
    assert result == "reject"


def test_on_reject_marks_checkpoint_rejected_and_reverts(tmp_path):
    registry = _make_registry_with_stable(tmp_path)
    # Add a canary candidate
    from core.schemas.checkpoint import CheckpointManifest
    import time
    canary = CheckpointManifest(
        checkpoint_id="ckpt-canary", run_id="run-1", global_step=200,
        parent_checkpoint_id="ckpt-stable", model_family="dummy_vla",
        model_adapter_version="0.1", algorithm_id="bc",
        official_repo_ref="none", official_config_hash="none", training_config_hash="none",
        artifact_uri=str(tmp_path / "canary.pkl"), artifact_format="full_weights",
        checksum="def456", observation_spec_hash="x", action_spec_hash="y",
        normalizer_spec_hash="z", compatible_robot_types=["sim"],
        compatible_embodiments=["sim_v1"], metrics={}, rollout_status="canary",
        created_at_ns=int(time.time_ns()),
    )
    registry._registry["ckpt-canary"] = canary

    ctrl = CanaryController()
    ctrl.on_reject(registry, "ckpt-canary")

    assert registry.get("ckpt-canary").rollout_status == "rejected"
    assert registry.get_latest_stable().checkpoint_id == "ckpt-stable"
