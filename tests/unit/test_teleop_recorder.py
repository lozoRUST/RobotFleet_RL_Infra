import pytest
from actor.runtime.teleop_recorder import TeleopRecorder
from core.schemas.episode import InterventionSegment


def test_begin_end_intervention_creates_segment():
    recorder = TeleopRecorder()
    recorder.begin_intervention(frame_idx=5, operator_id="op1", reason="correction")
    seg = recorder.end_intervention(frame_idx=10, quality="usable")
    assert isinstance(seg, InterventionSegment)
    assert seg.start_frame == 5
    assert seg.end_frame == 10
    assert seg.operator_id == "op1"
    assert seg.quality == "usable"
    assert seg.intervention_type == "teleop_takeover"


def test_get_segments_accumulates():
    recorder = TeleopRecorder()
    recorder.begin_intervention(0, "op1", "fix")
    recorder.end_intervention(5, "usable")
    recorder.begin_intervention(20, "op1", "fix2")
    recorder.end_intervention(25, "partial")
    segs = recorder.get_segments()
    assert len(segs) == 2
    assert segs[1].start_frame == 20


def test_flush_calls_executor_and_begins():
    from unittest.mock import MagicMock
    recorder = TeleopRecorder()
    executor = MagicMock()
    recorder.flush(executor=executor, frame_idx=3, operator_id="op2", reason="safety")
    executor.flush_on_intervention.assert_called_once()
    assert recorder.is_active


def test_end_without_begin_raises():
    recorder = TeleopRecorder()
    with pytest.raises(RuntimeError, match="intervention"):
        recorder.end_intervention(frame_idx=5, quality="usable")


def test_is_active_flag():
    recorder = TeleopRecorder()
    assert not recorder.is_active
    recorder.begin_intervention(0, "op1", None)
    assert recorder.is_active
    recorder.end_intervention(5, "usable")
    assert not recorder.is_active
