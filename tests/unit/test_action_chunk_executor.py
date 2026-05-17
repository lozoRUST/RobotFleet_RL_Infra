import numpy as np
import pytest
from actor.runtime.action_chunk_executor import ActionChunkExecutor

def test_next_action_returns_correct_step():
    executor = ActionChunkExecutor(action_horizon=4, action_dim=7, requery_at_step=3)
    chunk = np.arange(28, dtype=float).reshape(4, 7)
    executor.set_chunk(chunk, checkpoint_id="ckpt-1")
    a0 = executor.next_action(t_ns=0)
    a1 = executor.next_action(t_ns=1)
    assert np.allclose(a0, chunk[0])
    assert np.allclose(a1, chunk[1])

def test_should_requery_after_horizon():
    executor = ActionChunkExecutor(action_horizon=4, action_dim=7, requery_at_step=3)
    chunk = np.zeros((4, 7))
    executor.set_chunk(chunk, checkpoint_id="ckpt-1")
    assert not executor.should_requery_policy()  # step 0
    executor.next_action(0); executor.next_action(1); executor.next_action(2)
    # step 3 == requery_at_step — should requery
    assert executor.should_requery_policy()

def test_flush_on_intervention_resets_buffer():
    executor = ActionChunkExecutor(action_horizon=4, action_dim=7, requery_at_step=3)
    chunk = np.ones((4, 7))
    executor.set_chunk(chunk, checkpoint_id="ckpt-1")
    executor.next_action(0)
    executor.flush_on_intervention()
    assert executor.should_requery_policy()

def test_no_chunk_raises():
    executor = ActionChunkExecutor(action_horizon=4, action_dim=7, requery_at_step=3)
    with pytest.raises(RuntimeError, match="No chunk"):
        executor.next_action(0)
