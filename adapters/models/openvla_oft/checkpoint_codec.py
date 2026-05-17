from __future__ import annotations
import hashlib, os, uuid
from core.contracts.checkpoint_codec import CompatibilityReport
from core.contracts.training_bridge import TrainableHandle
from core.schemas.checkpoint import CheckpointArtifact
from core.schemas.specs import ActionSpec, ObservationSpec
from core.validation.schema_validator import spec_hash


class OpenVLAOFTCheckpointCodec:
    """Checkpoint codec for OpenVLA-OFT models.

    Supports three export modes:
    - lora_adapter: saves LoRA delta weights (or full state_dict for M3)
    - merged_weights: saves full merged model (or full state_dict for M3)
    - component_bundle: saves action_head + proprio_projector state dicts
    """

    def export_for_actor(self, model: TrainableHandle, cfg: dict) -> CheckpointArtifact:
        import torch
        store_uri = cfg.get("checkpoint_store_uri", "/tmp/robotfleet/checkpoints")
        export_mode = cfg.get("export_mode", "component_bundle")
        os.makedirs(store_uri, exist_ok=True)
        ckpt_id = str(uuid.uuid4())[:8]

        if export_mode == "component_bundle":
            path = os.path.join(store_uri, f"{ckpt_id}_bundle.pt")
            bundle = {}
            if hasattr(model, "action_head") and model.action_head is not None:
                bundle["action_head"] = model.action_head.state_dict()
            if hasattr(model, "proprio_projector") and model.proprio_projector is not None:
                bundle["proprio_projector"] = model.proprio_projector.state_dict()
            torch.save(bundle, path)
            artifact_format = "component_bundle"

        elif export_mode == "lora_adapter":
            path = os.path.join(store_uri, f"{ckpt_id}_lora.pt")
            # M3: save VLA state_dict as LoRA proxy (real impl uses peft.save_pretrained)
            vla_state = model.vla.state_dict() if hasattr(model, "vla") and model.vla is not None else {}
            torch.save(vla_state, path)
            artifact_format = "lora_adapter"

        else:  # full_weights or merged_weights
            path = os.path.join(store_uri, f"{ckpt_id}_full.pt")
            vla_state = model.vla.state_dict() if hasattr(model, "vla") and model.vla is not None else {}
            torch.save(vla_state, path)
            artifact_format = "full_weights"

        with open(path, "rb") as f:
            checksum = hashlib.sha256(f.read()).hexdigest()

        return CheckpointArtifact(
            checkpoint_id=ckpt_id,
            artifact_uri=path,
            artifact_format=artifact_format,
            checksum=checksum,
            model_family="openvla_oft",
            extras={
                "export_mode": export_mode,
                "global_step": getattr(model, "global_step", 0),
            },
        )

    def import_for_training(self, artifact: CheckpointArtifact, source) -> TrainableHandle:
        import torch
        from adapters.models.openvla_oft.source_adapter import OpenVLAOFTHandle
        _state = torch.load(artifact.artifact_uri, map_location="cpu", weights_only=True)
        return OpenVLAOFTHandle(
            vla=None, processor=None, action_head=None, proprio_projector=None,
            global_step=artifact.extras.get("global_step", 0),
        )

    def verify_compatibility(self, artifact: CheckpointArtifact,
                             action_spec: ActionSpec,
                             observation_spec: ObservationSpec) -> CompatibilityReport:
        issues = []
        if artifact.model_family != "openvla_oft":
            issues.append(f"model_family mismatch: expected 'openvla_oft', got '{artifact.model_family}'")

        expected_obs = artifact.extras.get("observation_spec_hash")
        if expected_obs and spec_hash(observation_spec) != expected_obs:
            issues.append("observation_spec_hash mismatch")

        expected_act = artifact.extras.get("action_spec_hash")
        if expected_act and spec_hash(action_spec) != expected_act:
            issues.append("action_spec_hash mismatch")

        return CompatibilityReport(compatible=len(issues) == 0, issues=issues)
