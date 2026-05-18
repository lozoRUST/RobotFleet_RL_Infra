from __future__ import annotations
import math
import random


class CanaryController:
    """Controls canary rollout and rollback of checkpoints across the actor fleet.

    Canary flow:
    1. select_canary_actors() — pick a small fraction of actors
    2. Deploy new checkpoint to canary actors only
    3. evaluate_canary() — compare metrics against thresholds
    4. If approve: mark checkpoint stable, fanout to full fleet
    5. If reject: on_reject() marks checkpoint rejected, fleet reverts to previous stable
    """

    def select_canary_actors(self, fleet: list[str], fraction: float = 0.1) -> list[str]:
        """Pick at least 1 and at most len(fleet) actors for canary rollout."""
        n = max(1, math.floor(len(fleet) * fraction))
        return random.sample(fleet, min(n, len(fleet)))

    def evaluate_canary(self, metrics: dict[str, float],
                        thresholds: dict[str, float]) -> str:
        """Compare metrics against thresholds.

        Convention:
        - For 'success_rate'-style metrics: metric must be >= threshold to pass.
        - For 'latency'-style metrics (key contains 'latency' or 'error'):
          metric must be <= threshold to pass.

        Returns "approve" if all checks pass, "reject" otherwise.
        """
        for key, threshold in thresholds.items():
            value = metrics.get(key)
            if value is None:
                return "reject"
            is_lower_better = any(s in key for s in ("latency", "error", "loss", "fail"))
            if is_lower_better:
                if value > threshold:
                    return "reject"
            else:
                if value < threshold:
                    return "reject"
        return "approve"

    def on_reject(self, registry, checkpoint_id: str) -> None:
        """Mark the canary checkpoint as rejected. Registry retains previous stable."""
        manifest = registry.get(checkpoint_id)
        if manifest is not None:
            manifest.rollout_status = "rejected"
        # latest_stable is unchanged — fleet stays on previous stable checkpoint
