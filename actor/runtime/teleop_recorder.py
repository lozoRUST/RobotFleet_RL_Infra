from __future__ import annotations
from core.schemas.episode import InterventionSegment


class TeleopRecorder:
    """Records human teleop intervention segments during an episode.

    Integrates with ActionChunkExecutor (via flush()) and EpisodeBuilder
    (via get_segments()) to annotate episodes with intervention metadata.
    """

    def __init__(self):
        self._segments: list[InterventionSegment] = []
        self._start_frame: int | None = None
        self._operator_id: str | None = None
        self._reason: str | None = None

    @property
    def is_active(self) -> bool:
        return self._start_frame is not None

    def begin_intervention(self, frame_idx: int, operator_id: str | None,
                           reason: str | None) -> None:
        """Mark the start of a human takeover."""
        self._start_frame = frame_idx
        self._operator_id = operator_id
        self._reason = reason

    def end_intervention(self, frame_idx: int,
                         quality: str = "usable") -> InterventionSegment:
        """Mark the end of a human takeover. Returns the completed InterventionSegment."""
        if self._start_frame is None:
            raise RuntimeError("No active intervention to end. Call begin_intervention first.")
        seg = InterventionSegment(
            start_frame=self._start_frame,
            end_frame=frame_idx,
            intervention_type="teleop_takeover",
            operator_id=self._operator_id,
            reason=self._reason,
            quality=quality,
        )
        self._segments.append(seg)
        self._start_frame = None
        self._operator_id = None
        self._reason = None
        return seg

    def flush(self, executor, frame_idx: int, operator_id: str | None = None,
              reason: str | None = None) -> None:
        """Signal intervention to ActionChunkExecutor and begin recording."""
        executor.flush_on_intervention()
        self.begin_intervention(frame_idx=frame_idx, operator_id=operator_id, reason=reason)

    def get_segments(self) -> list[InterventionSegment]:
        """Return all completed InterventionSegment objects."""
        return list(self._segments)
