from __future__ import annotations
import dataclasses
from cloud.replay.online_buffer import OnlineBuffer
from cloud.sampler.task_balanced_sampler import TaskBalancedAdaptiveSampler
from cloud.distribution.checkpoint_registry import CheckpointRegistry
from core.registry.model_registry import ModelAdapterStack
from core.schemas.specs import NormalizerSpec
from learner.checkpoint_exporter import CheckpointExporter

@dataclasses.dataclass
class TrainLoopConfig:
    publish_every_steps: int
    batch_size: int
    checkpoint_store_uri: str
    max_steps: int

@dataclasses.dataclass
class TrainLoopResult:
    total_steps: int
    checkpoints_published: int

class TrainLoop:
    def __init__(self, model_stack: ModelAdapterStack, algo, online_buffer: OnlineBuffer,
                 sampler: TaskBalancedAdaptiveSampler, cfg: TrainLoopConfig):
        self.model_stack = model_stack
        self.algo = algo
        self.online_buffer = online_buffer
        self.sampler = sampler
        self.cfg = cfg
        self.registry = CheckpointRegistry()
        source = model_stack.source.resolve_source({})
        capability = model_stack.source.inspect_capabilities(source)
        algo.validate_capability(capability)
        self.trainable = model_stack.training_bridge.build_trainable_model(
            source, {"checkpoint_store_uri": cfg.checkpoint_store_uri}
        )
        self.algo_state = algo.initialize(self.trainable, {})
        obs_spec = model_stack.observation_codec.observation_spec()
        action_spec = model_stack.action_codec.action_spec()
        norm_spec = NormalizerSpec(source="infra_computed", asset_uri="", asset_id=None, unnorm_key=None, stats_hash="0")
        self.exporter = CheckpointExporter(
            registry=self.registry,
            run_id="run-train",
            model_stack=model_stack,
            export_cfg={"checkpoint_store_uri": cfg.checkpoint_store_uri},
        )
        self._obs_spec = obs_spec
        self._action_spec = action_spec
        self._norm_spec = norm_spec

    def run(self) -> TrainLoopResult:
        checkpoints_published = 0
        for step in range(self.cfg.max_steps):
            sample_spec = self.sampler.sample(self.cfg.batch_size, self.algo.sampling_constraints())
            batch = self.model_stack.data_bridge.build_training_batch(
                [sample_spec], self.online_buffer
            )
            loss = self.algo.compute_loss(self.trainable, batch, self.algo_state,
                                          self.model_stack.training_bridge)
            # BC plugin only computes loss; optimizer step must be called explicitly.
            # DummyTrainingBridge.optimizer_step signature: (self, model, loss)
            self.model_stack.training_bridge.optimizer_step(self.trainable, loss)
            self.sampler.update_metrics({}, {})
            if (step + 1) % self.cfg.publish_every_steps == 0:
                self.exporter.export_and_publish(
                    self.trainable, step + 1, self.algo.name,
                    self._obs_spec, self._action_spec, self._norm_spec
                )
                checkpoints_published += 1
        return TrainLoopResult(total_steps=self.cfg.max_steps,
                               checkpoints_published=checkpoints_published)
