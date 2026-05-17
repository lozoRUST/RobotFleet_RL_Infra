from __future__ import annotations
import time
from cloud.distribution.checkpoint_registry import CheckpointRegistry
from core.contracts.training_bridge import TrainableHandle
from core.registry.model_registry import ModelAdapterStack
from core.schemas.checkpoint import CheckpointManifest
from core.validation.schema_validator import spec_hash

class CheckpointExporter:
    def __init__(self, registry: CheckpointRegistry, run_id: str,
                 model_stack: ModelAdapterStack, export_cfg: dict):
        self.registry = registry
        self.run_id = run_id
        self.model_stack = model_stack
        self.export_cfg = export_cfg

    def export_and_publish(self, trainable: TrainableHandle,
                           global_step: int, algo_id: str,
                           obs_spec, action_spec, norm_spec) -> str:
        artifact = self.model_stack.checkpoint_codec.export_for_actor(
            trainable, self.export_cfg
        )
        manifest = CheckpointManifest(
            checkpoint_id=artifact.checkpoint_id,
            run_id=self.run_id,
            global_step=global_step,
            parent_checkpoint_id=None,
            model_family=self.model_stack.family,
            model_adapter_version="0.1",
            algorithm_id=algo_id,
            official_repo_ref="none",
            official_config_hash="none",
            training_config_hash="none",
            artifact_uri=artifact.artifact_uri,
            artifact_format=artifact.artifact_format,
            checksum=artifact.checksum,
            observation_spec_hash=spec_hash(obs_spec),
            action_spec_hash=spec_hash(action_spec),
            normalizer_spec_hash=spec_hash(norm_spec),
            compatible_robot_types=["sim"],
            compatible_embodiments=["sim_v1"],
            metrics={},
            rollout_status="candidate",
            created_at_ns=time.time_ns(),
        )
        self.registry.publish_candidate(manifest)
        self.registry.mark_stable(manifest.checkpoint_id)
        return manifest.checkpoint_id
