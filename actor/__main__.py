"""Entry point for the Actor service.

Run with:
    python -m actor
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys

import yaml

from cloud.ingestion.nats_event_bus import NATSEventBus
from cloud.replay.object_store import create_object_store
from actor.edge_client.local_wal import LocalWAL
from actor.edge_client.uploader import EpisodeUploader, retry_pending_uploads

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("actor")

# ---------------------------------------------------------------------------
# Configuration from environment variables
# ---------------------------------------------------------------------------

NATS_URL = os.environ.get("NATS_URL", "nats://localhost:4222")
OBJECT_STORE_URI = os.environ.get("OBJECT_STORE_URI", "/tmp/robotfleet/episodes")
ACTOR_ID = os.environ.get("ACTOR_ID", "actor-0")
WAL_DIR = os.environ.get("WAL_DIR", "/tmp/robotfleet/wal")
CONFIG_PATH = os.environ.get("CONFIG_PATH", "configs/runs/fleet_bc_openpi.yaml")


def load_run_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class ActorService:
    """Manages the lifecycle of a single actor process."""

    def __init__(
        self,
        actor_id: str,
        nats_url: str,
        object_store_uri: str,
        wal_dir: str,
        run_config: dict,
    ):
        self.actor_id = actor_id
        self.nats_url = nats_url
        self.run_config = run_config

        # Core components
        self.event_bus = NATSEventBus()
        self.object_store = create_object_store(object_store_uri)
        self.wal = LocalWAL(wal_dir)
        self.uploader = EpisodeUploader(self.object_store, self.wal)

        # Checkpoint state
        self._latest_checkpoint: dict | None = None
        self._checkpoint_event = asyncio.Event()

        # Shutdown coordination
        self._shutdown_event = asyncio.Event()

    # ------------------------------------------------------------------
    # Checkpoint handling
    # ------------------------------------------------------------------

    async def _on_checkpoint(self, event: dict) -> None:
        logger.info(
            "Received checkpoint update: checkpoint_id=%s policy_version=%s",
            event.get("checkpoint_id", "?"),
            event.get("policy_version", "?"),
        )
        self._latest_checkpoint = event
        self._checkpoint_event.set()

    @property
    def latest_checkpoint(self) -> dict | None:
        return self._latest_checkpoint

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def run(self) -> None:
        # 1. Connect to NATS
        logger.info("Connecting to NATS at %s ...", self.nats_url)
        await self.event_bus.connect(servers=[self.nats_url])
        logger.info("NATS connected.")

        # 2. Subscribe to checkpoint updates for this actor
        checkpoint_topic = f"actor.{self.actor_id}.checkpoint"
        await self.event_bus.subscribe(checkpoint_topic, self._on_checkpoint)
        logger.info("Subscribed to %s", checkpoint_topic)

        # 3. Replay any pending WAL uploads from previous runs
        replayed = retry_pending_uploads(self.object_store, self.wal)
        if replayed:
            logger.info("WAL replay: uploaded %d pending episode(s).", replayed)
        else:
            logger.info("WAL replay: no pending uploads.")

        # 4. Main loop -- wait until shutdown is requested
        #    The actual robot control loop would integrate here, e.g.:
        #        while not self._shutdown_event.is_set():
        #            obs = await robot.observe()
        #            action = policy.act(obs)
        #            await robot.step(action)
        #            ...
        logger.info("Actor main loop running. Waiting for events...")
        await self._shutdown_event.wait()

    # ------------------------------------------------------------------
    # Graceful shutdown
    # ------------------------------------------------------------------

    def request_shutdown(self) -> None:
        logger.info("Shutdown requested.")
        self._shutdown_event.set()

    async def close(self) -> None:
        logger.info("Disconnecting from NATS...")
        await self.event_bus.disconnect()
        logger.info("Actor service stopped.")


async def _async_main() -> None:
    # Load run config
    run_config = load_run_config(CONFIG_PATH)

    logger.info("=" * 60)
    logger.info("RobotFleet Actor Service")
    logger.info("  actor_id         : %s", ACTOR_ID)
    logger.info("  nats_url         : %s", NATS_URL)
    logger.info("  object_store_uri : %s", OBJECT_STORE_URI)
    logger.info("  wal_dir          : %s", WAL_DIR)
    logger.info("  config_path      : %s", CONFIG_PATH)
    logger.info("  run_name         : %s", run_config.get("run", {}).get("name", "?"))
    logger.info("=" * 60)

    service = ActorService(
        actor_id=ACTOR_ID,
        nats_url=NATS_URL,
        object_store_uri=OBJECT_STORE_URI,
        wal_dir=WAL_DIR,
        run_config=run_config,
    )

    # Wire up OS signals for graceful shutdown
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, service.request_shutdown)

    try:
        await service.run()
    finally:
        await service.close()


def main() -> None:
    try:
        asyncio.run(_async_main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
