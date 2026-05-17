import pytest
from cloud.sampler.task_balanced_sampler import TaskBalancedAdaptiveSampler
from core.contracts.training_bridge import TrainStepOutput


def _make_sampler():
    return TaskBalancedAdaptiveSampler(
        task_ids=["task_a", "task_b"],
        window_size=100, alpha=1.5,
        online_ratio_min=0.2, online_ratio_max=0.8
    )


def test_record_loss_from_train_step_updates_ratios():
    sampler = _make_sampler()
    step = TrainStepOutput(
        loss_total=0.5,
        loss_by_task={"task_a": 0.6, "task_b": 0.4},
        loss_by_source={"online": 0.7, "offline": 0.3},
        global_step=1,
    )
    # Record many steps to shift ratios
    for _ in range(50):
        sampler.record_loss_from_train_step(step)
    ratio = sampler.online_ratio("task_a")
    assert 0.2 <= ratio <= 0.8


def test_online_ratio_by_task_returns_all_tasks():
    sampler = _make_sampler()
    ratios = sampler.online_ratio_by_task()
    assert "task_a" in ratios
    assert "task_b" in ratios
    assert all(0.2 <= v <= 0.8 for v in ratios.values())


def test_online_ratio_by_task_reflects_updates():
    sampler = _make_sampler()
    step = TrainStepOutput(
        loss_total=1.0,
        loss_by_task={"task_a": 1.0},
        loss_by_source={"online": 5.0, "offline": 0.1},  # heavy online → high ratio
        global_step=1,
    )
    for _ in range(200):
        sampler.record_loss_from_train_step(step)
    ratios = sampler.online_ratio_by_task()
    # With very high online loss, ratio should be near max
    assert ratios["task_a"] >= 0.5


def test_record_loss_from_train_step_ignores_unknown_tasks():
    sampler = _make_sampler()
    step = TrainStepOutput(
        loss_total=0.5,
        loss_by_task={"task_a": 0.5, "unknown_task": 0.5},
        loss_by_source={"online": 0.5, "offline": 0.5},
        global_step=1,
    )
    # Should not raise even if task_id not in sampler
    sampler.record_loss_from_train_step(step)
