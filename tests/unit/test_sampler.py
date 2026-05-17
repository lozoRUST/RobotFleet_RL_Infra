import pytest
from cloud.sampler.task_balanced_sampler import TaskBalancedAdaptiveSampler


def test_uniform_task_weights():
    sampler = TaskBalancedAdaptiveSampler(
        task_ids=["task_a", "task_b", "task_c"],
        window_size=200, alpha=1.5, online_ratio_min=0.2, online_ratio_max=0.8
    )
    weights = sampler.inter_task_weights()
    assert abs(weights["task_a"] - 1/3) < 1e-6
    assert abs(weights["task_b"] - 1/3) < 1e-6


def test_online_ratio_initialized_to_midpoint():
    sampler = TaskBalancedAdaptiveSampler(
        task_ids=["task_a"], window_size=200, alpha=1.5,
        online_ratio_min=0.2, online_ratio_max=0.8
    )
    ratio = sampler.online_ratio("task_a")
    assert 0.2 <= ratio <= 0.8


def test_online_ratio_clip():
    sampler = TaskBalancedAdaptiveSampler(
        task_ids=["task_a"], window_size=200, alpha=1.5,
        online_ratio_min=0.2, online_ratio_max=0.8
    )
    for _ in range(300):
        sampler.record_loss("task_a", online_loss=10.0, offline_loss=0.01)
    ratio = sampler.online_ratio("task_a")
    assert ratio <= 0.8


def test_online_ratio_floor():
    sampler = TaskBalancedAdaptiveSampler(
        task_ids=["task_a"], window_size=200, alpha=1.5,
        online_ratio_min=0.2, online_ratio_max=0.8
    )
    for _ in range(300):
        sampler.record_loss("task_a", online_loss=0.001, offline_loss=10.0)
    ratio = sampler.online_ratio("task_a")
    assert ratio >= 0.2


def test_sample_spec_respects_ratio():
    from core.contracts.replay_store import SampleSpec
    sampler = TaskBalancedAdaptiveSampler(
        task_ids=["task_a", "task_b"], window_size=200, alpha=1.5,
        online_ratio_min=0.2, online_ratio_max=0.8
    )
    spec = sampler.sample(batch_size=16, constraints={})
    assert isinstance(spec, SampleSpec)
    assert spec.batch_size == 16
    assert 0.2 <= spec.online_fraction <= 0.8
