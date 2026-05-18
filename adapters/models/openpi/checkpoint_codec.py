from __future__ import annotations
import hashlib
import os
import uuid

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

        return CheckpointArtifact(
            checkpoint_id=ckpt_id,
            artifact_uri=pt_path,
            artifact_format="state_dict",
            checksum=checksum,
            model_family="openpi",
            extras={"global_step": model.global_step},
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
            class _StateHolder(nn.Module):
                def forward(self, x):
                    return x
            target_model = _StateHolder()

        target_model.load_state_dict(state_dict)
        optimizer = torch.optim.AdamW(target_model.parameters(), lr=1e-4)
        return OpenPITrainableHandle(
            model=target_model,
            optimizer=optimizer,
            global_step=global_step,
        )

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
