from __future__ import annotations
import time
import uuid
from core.schemas.episode import EpisodeManifest
from core.schemas.frame import FrameRecord, ActionRecord, ObservationRef


class EpisodeBuilder:
    def __init__(self, run_id, actor_id, robot_id, robot_type, task_id,
                 domain_id, embodiment_id, model_family, model_adapter_version,
                 algorithm_id, policy_version, checkpoint_id,
                 observation_spec_hash, action_spec_hash, normalizer_spec_hash,
                 instruction, control_hz):
        self.episode_id = str(uuid.uuid4())
        self._run_id = run_id
        self._actor_id = actor_id
        self._robot_id = robot_id
        self._robot_type = robot_type
        self._task_id = task_id
        self._domain_id = domain_id
        self._embodiment_id = embodiment_id
        self._model_family = model_family
        self._model_adapter_version = model_adapter_version
        self._algorithm_id = algorithm_id
        self._policy_version = policy_version
        self._checkpoint_id = checkpoint_id
        self._observation_spec_hash = observation_spec_hash
        self._action_spec_hash = action_spec_hash
        self._normalizer_spec_hash = normalizer_spec_hash
        self._instruction = instruction
        self._control_hz = control_hz
        self._frames: list[FrameRecord] = []
        self._start_time_ns = time.time_ns()

    def add_frame(self, obs: dict, action: ActionRecord, reward: float | None,
                  done: bool, intervention: bool, t_ns: int) -> None:
        frame = FrameRecord(
            episode_id=self.episode_id,
            frame_idx=len(self._frames),
            t_ns=t_ns,
            observation_ref=ObservationRef(self.episode_id, len(self._frames), ""),
            action=action,
            reward=reward,
            done=done,
            action_source=action.action_source,
            intervention=intervention,
            success_signal=None,
            logprob=None, value=None, entropy=None,
            policy_trace={}, extras={}
        )
        self._frames.append(frame)

    def num_frames(self) -> int:
        return len(self._frames)

    def finalize(self, success: bool | None, termination_reason: str,
                 payload_uri: str, metadata_uri: str) -> EpisodeManifest:
        return EpisodeManifest(
            episode_id=self.episode_id,
            run_id=self._run_id,
            actor_id=self._actor_id,
            robot_id=self._robot_id,
            robot_type=self._robot_type,
            task_id=self._task_id,
            domain_id=self._domain_id,
            embodiment_id=self._embodiment_id,
            model_family=self._model_family,
            model_adapter_version=self._model_adapter_version,
            algorithm_id=self._algorithm_id,
            policy_version=self._policy_version,
            checkpoint_id=self._checkpoint_id,
            observation_spec_hash=self._observation_spec_hash,
            action_spec_hash=self._action_spec_hash,
            normalizer_spec_hash=self._normalizer_spec_hash,
            start_time_ns=self._start_time_ns,
            end_time_ns=time.time_ns(),
            num_frames=len(self._frames),
            control_hz=self._control_hz,
            instruction=self._instruction,
            success=success,
            reward_summary=None,
            termination_reason=termination_reason,
            payload_uri=payload_uri,
            metadata_uri=metadata_uri,
            reward_uri=None,
            intervention_segments=[],
            quality_flags={},
            payload_checksum=None,
            metadata_checksum=None,
            schema_version="1.0",
            policy_global_step=0,
            extras={}
        )
