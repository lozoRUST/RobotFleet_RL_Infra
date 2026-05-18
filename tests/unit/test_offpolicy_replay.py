import math, dataclasses
from core.contracts.replay_store import SampleSpec
from cloud.replay.nstep_buffer import NStepReturnBuffer, compute_nstep_return
from cloud.sampler.freshness_filter import FreshnessFilter

def test_nstep_return_single():
    G, done = compute_nstep_return([1.0, 1.0, 1.0], [False, False, True], 0.99, 3)
    assert abs(G - (1.0 + 0.99 + 0.99**2)) < 1e-5
    assert done is True

def test_nstep_return_no_terminal():
    G, done = compute_nstep_return([1.0, 1.0], [False, False], 0.99, 2)
    assert abs(G - (1.0 + 0.99)) < 1e-5
    assert done is False

def test_freshness_filter_offpolicy_always_fresh():
    f = FreshnessFilter(max_policy_lag_steps=math.inf)
    from tests.unit.test_replay import _make_manifest
    m = _make_manifest("ep-1", "task_a", 10)
    assert f.is_fresh(m, current_global_step=9999)

def test_freshness_filter_onpolicy_strict():
    f = FreshnessFilter(max_policy_lag_steps=0)
    from tests.unit.test_replay import _make_manifest
    import dataclasses
    m = _make_manifest("ep-1", "task_a", 10)
    m = dataclasses.replace(m, policy_global_step=100)
    assert not f.is_fresh(m, current_global_step=200)

def test_sample_spec_rl_fields():
    spec = SampleSpec(task_ids=["t"], batch_size=32, online_fraction=0.5,
                      max_policy_lag_steps=math.inf, n_step=3, discount=0.99,
                      require_next_obs=True, filter_intervention_frames=True)
    assert spec.n_step == 3
    assert spec.require_next_obs is True
