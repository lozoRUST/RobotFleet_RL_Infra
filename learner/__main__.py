"""Entry point for the Learner service.

Run with:  python -m learner
"""
from __future__ import annotations

import asyncio
import functools
import logging
import os
import signal
import sys
from pathlib import Path

import yaml

from cloud.ingestion.nats_event_bus import NATSEventBus
from cloud.replay.online_buffer import OnlineBuffer
from cloud.sampler.task_balanced_sampler import TaskBalancedAdaptiveSampler
from core.registry.algorithm_registry import AlgorithmRegistry
from core.registry.model_registry import ModelRegistry
from core.schemas.episode import EpisodeManifest
from learner.checkpoint_exporter import CheckpointExporter
from learner.metrics import start_metrics_server
from learner.train_loop import TrainLoop, TrainLoopConfig

log = logging.getLogger("learner")


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _load_yaml_config(path: str) -> dict:
    cfg_path = Path(path)
    if not cfg_path.exists():
        sys.exit(f"Config file not found: {cfg_path}")
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def _build_train_loop_config(cfg: dict) -> TrainLoopConfig:
    learner_cfg = cfg.get("learner", {})
    distribution_cfg = cfg.get("distribution", {})
    return TrainLoopConfig(
        publish_every_steps=learner_cfg.get("publish_every_steps", 50),
        batch_size=learner_cfg.get("batch_size", 32),
        checkpoint_store_uri=distribution_cfg.get(
            "checkpoint_store_uri", "/tmp/robotfleet/checkpoints"
        ),
        max_steps=learner_cfg.get("max_steps", 10_000),
    )


def _episode_from_event(event: dict) -> EpisodeManifest:
    """Construct an EpisodeManifest from a validated-episode NATS event payload."""
    return EpisodeManifest(
        episode_id=event["episode_id"],
        run_id=event.get("run_id", ""),
        actor_id=event.get("actor_id", ""),
        robot_id=event.get("robot_id", ""),
        robot_type=event.get("robot_type", ""),
        task_id=event["task_id"],
        domain_id=event.get("domain_id", ""),
        embodiment_id=event.get("embodiment_id", ""),
        model_family=event.get("model_family", ""),
        model_adapter_version=event.get("model_adapter_version", ""),
        algorithm_id=event.get("algorithm_id", ""),
        policy_version=event.get("policy_version", ""),
        checkpoint_id=event.get("checkpoint_id", ""),
        observation_spec_hash=event.get("observation_spec_hash", ""),
        action_spec_hash=event.get("action_spec_hash", ""),
        normalizer_spec_hash=event.get("normalizer_spec_hash", ""),
        start_time_ns=event.get("start_time_ns", 0),
        end_time_ns=event.get("end_time_ns", 0),
        num_frames=event.get("num_frames", 0),
        control_hz=event.get("control_hz", 10.0),
        instruction=event.get("instruction", ""),
        success=event.get("success"),
        reward_summary=event.get("reward_summary"),
        termination_reason=event.get("termination_reason", "success"),
        payload_uri=event.get("payload_uri", ""),
        metadata_uri=event.get("metadata_uri", ""),
        reward_uri=event.get("reward_uri"),
        intervention_segments=event.get("intervention_segments", []),
        quality_flags=event.get("quality_flags", {}),
        payload_checksum=event.get("payload_checksum"),
        metadata_checksum=event.get("metadata_checksum"),
        schema_version=event.get("schema_version", "1.0"),
        policy_global_step=event.get("policy_global_step", 0),
        extras=event.get("extras", {}),
    )


# ---------------------------------------------------------------------------
# Main async entry
# ---------------------------------------------------------------------------

async def _run() -> None:
    # ---- Environment variables -------------------------------------------
    nats_url = os.environ.get("NATS_URL", "nats://localhost:4222")
    config_path = os.environ.get(
        "CONFIG_PATH", "configs/runs/fleet_bc_openpi.yaml"
    )
    metrics_port = int(os.environ.get("METRICS_PORT", "8000"))

    # ---- Load YAML config ------------------------------------------------
    log.info("Loading config from %s", config_path)
    cfg = _load_yaml_config(config_path)
    run_name = cfg.get("run", {}).get("name", "learner")
    log.info("Run name: %s", run_name)

    # ---- Prometheus metrics ----------------------------------------------
    log.info("Starting Prometheus metrics server on port %d", metrics_port)
    start_metrics_server(metrics_port)

    # ---- Build model stack and algorithm ---------------------------------
    log.info("Creating model stack (family=%s)", cfg["model"]["family"])
    model_stack = ModelRegistry.create(cfg["model"])

    log.info("Creating algorithm (plugin=%s)", cfg["algorithm"]["plugin"])
    algo = AlgorithmRegistry.create(cfg["algorithm"])

    # ---- Replay buffer and sampler ---------------------------------------
    online_buffer = OnlineBuffer()
    task_ids = [t["task_id"] for t in cfg.get("tasks", [])]
    sampler_cfg = cfg.get("sampler", {})
    sampler = TaskBalancedAdaptiveSampler(
        task_ids=task_ids,
        window_size=sampler_cfg.get("window_size", 200),
        alpha=sampler_cfg.get("online_boost_alpha", 1.5),
        online_ratio_min=sampler_cfg.get("online_ratio_min", 0.2),
        online_ratio_max=sampler_cfg.get("online_ratio_max", 0.8),
    )
    log.info("Sampler ready — tasks: %s", task_ids)

    # ---- NATS event bus --------------------------------------------------
    event_bus = NATSEventBus()
    log.info("Connecting to NATS at %s", nats_url)
    await event_bus.connect(servers=[nats_url])
    log.info("NATS connected")

    # Subscribe to validated episodes — ingest into online buffer
    async def _on_episode_validated(event: dict) -> None:
        try:
            manifest = _episode_from_event(event)
            online_buffer.add_episode(manifest)
            log.info(
                "Ingested episode %s (task=%s, frames=%d)",
                manifest.episode_id,
                manifest.task_id,
                manifest.num_frames,
            )
        except Exception:
            log.exception("Failed to ingest episode event")

    await event_bus.subscribe("episode.validated", _on_episode_validated)
    log.info("Subscribed to 'episode.validated'")

    # ---- Build TrainLoop -------------------------------------------------
    loop_cfg = _build_train_loop_config(cfg)
    log.info(
        "TrainLoop config — max_steps=%d, batch_size=%d, publish_every=%d",
        loop_cfg.max_steps,
        loop_cfg.batch_size,
        loop_cfg.publish_every_steps,
    )
    train_loop = TrainLoop(
        model_stack=model_stack,
        algo=algo,
        online_buffer=online_buffer,
        sampler=sampler,
        cfg=loop_cfg,
    )

    # ---- Hook: publish NATS event after each checkpoint export -----------
    # TrainLoop.run() is synchronous, so we wrap the exporter method to
    # schedule an async NATS publish from the executor thread.
    ev_loop = asyncio.get_running_loop()
    _original_export = train_loop.exporter.export_and_publish

    @functools.wraps(_original_export)
    def _export_and_notify(*args, **kwargs):
        checkpoint_id = _original_export(*args, **kwargs)
        # Fetch the manifest that was just marked stable
        manifest = train_loop.registry.get(checkpoint_id)
        if manifest is not None:
            future = asyncio.run_coroutine_threadsafe(
                event_bus.publish(
                    "checkpoint.stable.ready",
                    {
                        "checkpoint_id": manifest.checkpoint_id,
                        "run_id": manifest.run_id,
                        "global_step": manifest.global_step,
                        "artifact_uri": manifest.artifact_uri,
                    },
                ),
                ev_loop,
            )
            # Wait for the publish to complete (with a timeout to avoid hangs)
            try:
                future.result(timeout=10)
                log.info(
                    "Published 'checkpoint.stable.ready' for checkpoint %s (step %d)",
                    manifest.checkpoint_id,
                    manifest.global_step,
                )
            except Exception:
                log.exception(
                    "Failed to publish NATS event for checkpoint %s",
                    checkpoint_id,
                )
        return checkpoint_id

    train_loop.exporter.export_and_publish = _export_and_notify

    # ---- Shutdown handling ------------------------------------------------
    shutdown_event = asyncio.Event()

    def _signal_handler() -> None:
        log.info("Shutdown signal received — stopping after current step")
        shutdown_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        ev_loop.add_signal_handler(sig, _signal_handler)

    # ---- Run training in executor (sync code) ----------------------------
    log.info("Starting training loop")
    result = await ev_loop.run_in_executor(None, train_loop.run)
    log.info(
        "Training complete — steps=%d, checkpoints_published=%d",
        result.total_steps,
        result.checkpoints_published,
    )

    # ---- Teardown --------------------------------------------------------
    log.info("Disconnecting from NATS")
    await event_bus.disconnect()
    log.info("Learner service shut down cleanly")


# ---------------------------------------------------------------------------
# Script entry
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    log.info("=== RobotFleet Learner Service starting ===")
    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        log.info("Interrupted — exiting")


if __name__ == "__main__":
    main()
