from learner.metrics import (
    train_step_loss, checkpoint_export_latency_seconds, sampler_online_ratio
)
from actor.edge_client.metrics import (
    episode_upload_latency_seconds, action_chunk_underrun_total, policy_query_frequency
)

def test_learner_metrics_exist():
    assert train_step_loss is not None
    assert checkpoint_export_latency_seconds is not None
    assert sampler_online_ratio is not None

def test_actor_metrics_exist():
    assert episode_upload_latency_seconds is not None
    assert action_chunk_underrun_total is not None
    assert policy_query_frequency is not None

def test_train_step_loss_settable():
    train_step_loss.set(0.5)
    assert train_step_loss._value.get() == 0.5

def test_sampler_online_ratio_labels():
    sampler_online_ratio.labels(task_id="task_a").set(0.7)
    # Should not raise

def test_action_chunk_underrun_incrementable():
    before = action_chunk_underrun_total._value.get()
    action_chunk_underrun_total.inc()
    assert action_chunk_underrun_total._value.get() == before + 1

def test_upload_latency_observable():
    with checkpoint_export_latency_seconds.time():
        pass  # should not raise
