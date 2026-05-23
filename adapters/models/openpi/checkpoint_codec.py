from __future__ import annotations
import hashlib
import os
import uuid
from typing import Any

import torch
import torch.nn as nn

from core.contracts.checkpoint_codec import CompatibilityReport
from core.contracts.training_bridge import TrainableHandle
from core.schemas.checkpoint import CheckpointArtifact
from core.schemas.specs import ActionSpec, ObservationSpec
from core.validation.schema_validator import spec_hash


class OpenPITrainableHandle(TrainableHandle):
    """Handle wrapping a PI0Pytorch nn.Module + its optimizer."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        global_step: int = 0,
    ):
        self.model = model
        self.optimizer = optimizer
        self.global_step = global_step


class OpenPICheckpointCodec:
    """Checkpoint codec for OpenPI (pi0) PyTorch models.

    Exports: torch.save(state_dict, path)  ->  <uuid>.pt
    Imports: torch.load(path) -> state_dict -> model.load_state_dict()
    """

    def export_for_actor(
        self, model: OpenPITrainableHandle, cfg: dict
    ) -> CheckpointArtifact:
        store_uri = cfg.get("checkpoint_store_uri", "/tmp/robotfleet/checkpoints")
        os.makedirs(store_uri, exist_ok=True)
        ckpt_id = str(uuid.uuid4())[:8]
        pt_path = os.path.join(store_uri, f"{ckpt_id}.pt")

        payload = {
            "state_dict": model.model.state_dict(),
            "global_step": model.global_step,
        }
        torch.save(payload, pt_path)

        with open(pt_path, "rb") as f:
            checksum = hashlib.sha256(f.read()).hexdigest()

        extras: dict[str, Any] = {"global_step": model.global_step}
        # Record spec hashes when provided so verify_compatibility can check them
        if cfg.get("observation_spec_hash"):
            extras["observation_spec_hash"] = cfg["observation_spec_hash"]
        if cfg.get("action_spec_hash"):
            extras["action_spec_hash"] = cfg["action_spec_hash"]

        return CheckpointArtifact(
            checkpoint_id=ckpt_id,
            artifact_uri=pt_path,
            artifact_format="full_weights",
            checksum=checksum,
            model_family="openpi",
            extras=extras,
        )

    def import_for_training(
        self,
        artifact: CheckpointArtifact,
        source,
        target_model: nn.Module | None = None,
    ) -> OpenPITrainableHandle:
        payload = torch.load(artifact.artifact_uri, map_location="cpu", weights_only=True)
        state_dict = payload["state_dict"]
        global_step = payload.get("global_step", 0)

        if target_model is None:
            raise ValueError(
                "target_model is required for import_for_training. "
                "Build a model with build_pi0_torch() first."
            )

        target_model.load_state_dict(state_dict)
        optimizer = torch.optim.AdamW(target_model.parameters(), lr=1e-4)
        return OpenPITrainableHandle(
            model=target_model,
            optimizer=optimizer,
            global_step=global_step,
        )

    def load_for_actor_runtime(
        self, artifact: CheckpointArtifact, runtime_cfg: dict
    ) -> nn.Module:
        """Load checkpoint for actor inference runtime."""
        path = artifact.artifact_uri
        data = torch.load(path, map_location="cpu", weights_only=True)
        state_dict = data.get("state_dict", data)

        # Build model from config if provided
        from adapters.models.openpi.model.config import Pi0AdapterConfig
        from adapters.models.openpi.model.pi0_model import build_pi0_torch

        cfg = Pi0AdapterConfig(**runtime_cfg) if runtime_cfg else Pi0AdapterConfig()
        model = build_pi0_torch(cfg)
        model.load_state_dict(state_dict)
        model.eval()
        return model

    def verify_compatibility(
        self,
        artifact: CheckpointArtifact,
        action_spec: ActionSpec,
        observation_spec: ObservationSpec,
    ) -> CompatibilityReport:
        issues = []
        if artifact.model_family != "openpi":
            issues.append(
                f"model_family mismatch: expected 'openpi', got '{artifact.model_family}'"
            )
        expected_obs_hash = artifact.extras.get("observation_spec_hash")
        if expected_obs_hash and spec_hash(observation_spec) != expected_obs_hash:
            issues.append("observation_spec_hash mismatch")
        expected_act_hash = artifact.extras.get("action_spec_hash")
        if expected_act_hash and spec_hash(action_spec) != expected_act_hash:
            issues.append("action_spec_hash mismatch")
        return CompatibilityReport(compatible=len(issues) == 0, issues=issues)
