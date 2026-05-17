from __future__ import annotations
import math
import random
from collections import deque

from core.contracts.replay_store import SampleSpec
from core.contracts.training_bridge import TrainStepOutput


class TaskBalancedAdaptiveSampler:
    """
    Inter-task: uniform P(task=m) = 1/M.
    Intra-task: online_ratio = clip(softmax(alpha * online_loss, offline_loss), min, max).
    """

    def __init__(
        self,
        task_ids: list[str],
        window_size: int,
        alpha: float,
        online_ratio_min: float,
        online_ratio_max: float,
    ):
        self.task_ids = task_ids
        self.W = window_size
        self.alpha = alpha
        self.ratio_min = online_ratio_min
        self.ratio_max = online_ratio_max
        self._online_losses: dict[str, deque] = {
            t: deque(maxlen=window_size) for t in task_ids
        }
        self._offline_losses: dict[str, deque] = {
            t: deque(maxlen=window_size) for t in task_ids
        }

    def record_loss(
        self, task_id: str, online_loss: float, offline_loss: float
    ) -> None:
        self._online_losses[task_id].append(online_loss)
        self._offline_losses[task_id].append(offline_loss)

    def inter_task_weights(self) -> dict[str, float]:
        w = 1.0 / len(self.task_ids)
        return {t: w for t in self.task_ids}

    def online_ratio(self, task_id: str) -> float:
        on_buf = self._online_losses[task_id]
        off_buf = self._offline_losses[task_id]
        l_on = sum(on_buf) / len(on_buf) if on_buf else 0.5
        l_off = sum(off_buf) / len(off_buf) if off_buf else 0.5
        exp_on = math.exp(self.alpha * l_on)
        exp_off = math.exp(l_off)
        ratio = exp_on / (exp_on + exp_off)
        return max(self.ratio_min, min(self.ratio_max, ratio))

    def sample(self, batch_size: int, constraints: dict) -> SampleSpec:
        task_id = random.choice(self.task_ids)
        ratio = self.online_ratio(task_id)
        return SampleSpec(
            task_ids=[task_id],
            batch_size=batch_size,
            online_fraction=ratio,
            max_policy_lag_steps=constraints.get("max_policy_lag_steps", 5000),
        )

    def update_metrics(
        self, loss_by_task: dict[str, float], loss_by_source: dict[str, float]
    ) -> None:
        online_loss = loss_by_source.get("online", 0.0)
        offline_loss = loss_by_source.get("offline", 0.0)
        for task_id, _ in loss_by_task.items():
            if task_id in self._online_losses:
                self.record_loss(task_id, online_loss, offline_loss)

    def record_loss_from_train_step(self, train_step_output: TrainStepOutput) -> None:
        """Unpack TrainStepOutput and update metrics via update_metrics()."""
        self.update_metrics(
            train_step_output.loss_by_task,
            train_step_output.loss_by_source
        )

    def online_ratio_by_task(self) -> dict[str, float]:
        """Return current online ratio for each task."""
        return {task_id: self.online_ratio(task_id) for task_id in self.task_ids}
