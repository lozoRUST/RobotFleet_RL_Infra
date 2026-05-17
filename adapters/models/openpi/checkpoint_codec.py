from __future__ import annotations
import hashlib, json, os, tarfile, uuid
from core.contracts.checkpoint_codec import CompatibilityReport
from core.contracts.training_bridge import TrainableHandle
from core.schemas.checkpoint import CheckpointArtifact
from core.schemas.specs import ActionSpec, ObservationSpec
from core.validation.schema_validator import spec_hash


class OpenPITrainableHandle(TrainableHandle):
    """Lightweight handle wrapping OpenPI JAX params for RobotFleet infra."""
    def __init__(self, params: dict, global_step: int = 0):
        self.params = params
        self.global_step = global_step


class OpenPICheckpointCodec:
    """Checkpoint codec for OpenPI (pi0) models.

    Exports params as a .tar.gz tarball containing params.json.
    Production use would store JAX pytrees; here we use JSON for M2 smoke testing.
    """

    def export_for_actor(self, model: TrainableHandle, cfg: dict) -> CheckpointArtifact:
        store_uri = cfg.get("checkpoint_store_uri", "/tmp/robotfleet/checkpoints")
        os.makedirs(store_uri, exist_ok=True)
        ckpt_id = str(uuid.uuid4())[:8]
        tarball_path = os.path.join(store_uri, f"{ckpt_id}.tar.gz")

        # Write params.json inside tarball
        params_str = json.dumps(getattr(model, "params", {}), default=str)
        params_bytes = params_str.encode()

        with tarfile.open(tarball_path, "w:gz") as tar:
            import io
            info = tarfile.TarInfo(name=f"{ckpt_id}/params.json")
            info.size = len(params_bytes)
            tar.addfile(info, io.BytesIO(params_bytes))

        with open(tarball_path, "rb") as f:
            checksum = hashlib.sha256(f.read()).hexdigest()

        return CheckpointArtifact(
            checkpoint_id=ckpt_id,
            artifact_uri=tarball_path,
            artifact_format="full_weights",
            checksum=checksum,
            model_family="openpi",
            extras={"global_step": getattr(model, "global_step", 0)},
        )

    def import_for_training(self, artifact: CheckpointArtifact, source) -> OpenPITrainableHandle:
        with tarfile.open(artifact.artifact_uri, "r:gz") as tar:
            for member in tar.getmembers():
                if member.name.endswith("params.json"):
                    f = tar.extractfile(member)
                    params = json.loads(f.read().decode())
                    return OpenPITrainableHandle(
                        params=params,
                        global_step=artifact.extras.get("global_step", 0),
                    )
        return OpenPITrainableHandle(params={})

    def verify_compatibility(self, artifact: CheckpointArtifact,
                             action_spec: ActionSpec,
                             observation_spec: ObservationSpec) -> CompatibilityReport:
        issues = []
        if artifact.model_family != "openpi":
            issues.append(f"model_family mismatch: expected 'openpi', got '{artifact.model_family}'")

        # Check spec hashes if stored in artifact extras
        expected_obs_hash = artifact.extras.get("observation_spec_hash")
        if expected_obs_hash and spec_hash(observation_spec) != expected_obs_hash:
            issues.append("observation_spec_hash mismatch")

        expected_act_hash = artifact.extras.get("action_spec_hash")
        if expected_act_hash and spec_hash(action_spec) != expected_act_hash:
            issues.append("action_spec_hash mismatch")

        return CompatibilityReport(compatible=len(issues) == 0, issues=issues)
