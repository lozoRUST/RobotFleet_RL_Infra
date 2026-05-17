from __future__ import annotations
import numpy as np
from core.schemas.frame import ActionRecord
from core.schemas.specs import ActionSpec


class OpenVLAOFTActionCodec:
    """Action codec for OpenVLA-OFT models using L1 regression head.

    Output format: (num_open_loop_steps, action_dim) array.
    Default: action_dim=7 (Libero 6-DOF + gripper), action_horizon=8.
    """

    def __init__(self, action_dim: int = 7, action_horizon: int = 8,
                 control_hz: float = 10.0, unnorm_key: str = ""):
        self._action_dim = action_dim
        self._action_horizon = action_horizon
        self._control_hz = control_hz
        self._unnorm_key = unnorm_key

    def action_spec(self) -> ActionSpec:
        return ActionSpec(
            action_type="continuous_chunk",
            action_dim=self._action_dim,
            action_horizon=self._action_horizon,
            control_hz=self._control_hz,
            normalized=True,
            normalization_key=self._unnorm_key or None,
            gripper_dim=1,
        )

    def decode_model_output(self, raw_output) -> ActionRecord:
        """Decode L1 head output (horizon, dim) array → ActionRecord."""
        if isinstance(raw_output, dict):
            arr = np.asarray(raw_output["actions"], dtype=np.float32)
        else:
            arr = np.asarray(raw_output, dtype=np.float32)
        return ActionRecord(values=arr.flatten().tolist(), action_source="policy")

    def encode_training_action(self, action: ActionRecord) -> np.ndarray:
        """Reshape flat values to (horizon, dim). Normalization applied at training time."""
        arr = np.array(action.values, dtype=np.float32)
        return arr.reshape(self._action_horizon, self._action_dim)

    def split_or_buffer_chunk(self, action: ActionRecord, control_step: int) -> np.ndarray:
        """Return single-step action at control_step % action_horizon."""
        arr = np.array(action.values, dtype=np.float32).reshape(
            self._action_horizon, self._action_dim
        )
        return arr[control_step % self._action_horizon]
