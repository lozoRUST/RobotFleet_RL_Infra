from __future__ import annotations
import hashlib, os, pickle, time, uuid
from core.contracts.checkpoint_codec import CompatibilityReport
from core.contracts.training_bridge import TrainableHandle
from core.schemas.checkpoint import CheckpointArtifact
from core.schemas.specs import ActionSpec, ObservationSpec

class DummyCheckpointCodec:
    def export_for_actor(self, model: TrainableHandle, cfg: dict) -> CheckpointArtifact:
        store_uri = cfg.get("checkpoint_store_uri", "/tmp/robotfleet/checkpoints")
        os.makedirs(store_uri, exist_ok=True)
        ckpt_id = str(uuid.uuid4())[:8]
        path = os.path.join(store_uri, f"{ckpt_id}.pkl")
        with open(path, "wb") as f:
            pickle.dump(model, f)
        with open(path, "rb") as f:
            checksum = hashlib.sha256(f.read()).hexdigest()
        return CheckpointArtifact(
            checkpoint_id=ckpt_id,
            artifact_uri=path,
            artifact_format="full_weights",
            checksum=checksum,
            model_family="dummy_vla",
            extras={},
        )

    def import_for_training(self, artifact: CheckpointArtifact, source) -> TrainableHandle:
        with open(artifact.artifact_uri, "rb") as f:
            return pickle.load(f)

    def verify_compatibility(self, artifact: CheckpointArtifact,
                             action_spec: ActionSpec,
                             observation_spec: ObservationSpec) -> CompatibilityReport:
        if artifact.model_family != "dummy_vla":
            return CompatibilityReport(compatible=False, issues=["wrong family"])
        return CompatibilityReport(compatible=True, issues=[])
