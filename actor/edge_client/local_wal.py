from __future__ import annotations
import json
import pathlib
import dataclasses
from core.schemas.episode import EpisodeManifest


class LocalWAL:
    """Write-ahead log: persists episode manifests to disk for retry on upload failure."""
    def __init__(self, wal_dir: str):
        self.wal_dir = pathlib.Path(wal_dir)
        self.wal_dir.mkdir(parents=True, exist_ok=True)

    def append(self, manifest: EpisodeManifest) -> None:
        path = self.wal_dir / f"{manifest.episode_id}.json"
        with open(path, "w") as f:
            json.dump(dataclasses.asdict(manifest), f, default=str)

    def list_pending(self) -> list[str]:
        return [str(p) for p in self.wal_dir.glob("*.json")]

    def mark_done(self, episode_id: str) -> None:
        path = self.wal_dir / f"{episode_id}.json"
        if path.exists():
            path.unlink()
