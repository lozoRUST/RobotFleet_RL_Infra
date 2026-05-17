from __future__ import annotations
import numpy as np
from core.schemas.frame import ActionRecord
from core.schemas.specs import ActionSpec


class OpenPIActionCodec:
    """Action codec for OpenPI (pi0) models.

    Handles action chunks of shape (action_horizon, action_dim).
    Default horizon=16, dim=32 matching pi0 Libero configuration.
    """

    def __init__(self, action_horizon: int = 16, action_dim: int = 32,
                 control_hz: float = 10.0):
        self._action_horizon = action_horizon
        self._action_dim = action_dim
        self._control_hz = control_hz

    def action_spec(self) -> ActionSpec:
        return ActionSpec(
            action_type="continuous_chunk",
            action_dim=self._action_dim,
            action_horizon=self._action_horizon,
            control_hz=self._control_hz,
            normalized=True,
            normalization_key="libero_norm_stats",
            gripper_dim=1,
        )

    def decode_model_output(self, raw_output) -> ActionRecord:
        """Convert model output to ActionRecord.

        Accepts either {"actions": ndarray} or ndarray directly.
        """
        if isinstance(raw_output, dict):
            arr = np.asarray(raw_output["actions"], dtype=np.float32)
        else:
            arr = np.asarray(raw_output, dtype=np.float32)
        return ActionRecord(values=arr.flatten().tolist(), action_source="policy")

    def encode_training_action(self, action: ActionRecord) -> np.ndarray:
        """Reshape flat action values back to (horizon, dim)."""
        arr = np.array(action.values, dtype=np.float32)
        return arr.reshape(self._action_horizon, self._action_dim)

    def split_or_buffer_chunk(self, action: ActionRecord, control_step: int) -> np.ndarray:
        """Return single-step action at control_step % action_horizon."""
        arr = np.array(action.values, dtype=np.float32).reshape(
            self._action_horizon, self._action_dim
        )
        idx = control_step % self._action_horizon
        return arr[idx]
