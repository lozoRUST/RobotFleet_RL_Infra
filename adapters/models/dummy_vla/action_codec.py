from __future__ import annotations
import numpy as np
from core.schemas.frame import ActionRecord
from core.schemas.specs import ActionSpec

class DummyActionCodec:
    ACTION_DIM = 7
    ACTION_HORIZON = 8

    def action_spec(self) -> ActionSpec:
        return ActionSpec(
            action_type="continuous_chunk",
            action_dim=self.ACTION_DIM,
            action_horizon=self.ACTION_HORIZON,
            control_hz=10.0,
            normalized=False,
            normalization_key=None,
            gripper_dim=1,
        )

    def decode_model_output(self, raw_output) -> ActionRecord:
        arr = np.asarray(raw_output)
        return ActionRecord(values=arr.flatten().tolist(), action_source="policy")

    def encode_training_action(self, action: ActionRecord):
        return np.array(action.values).reshape(self.ACTION_HORIZON, self.ACTION_DIM)

    def split_or_buffer_chunk(self, action: ActionRecord, control_step: int) -> np.ndarray:
        arr = np.array(action.values).reshape(self.ACTION_HORIZON, self.ACTION_DIM)
        idx = control_step % self.ACTION_HORIZON
        return arr[idx]
