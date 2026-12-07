"""Lưu quỹ đạo (điểm tiếp xúc mặt đường) của từng phương tiện theo track_id."""

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

from src.utils.geometry import Point


@dataclass
class TrackHistory:
    """Lịch sử của một xe được ByteTrack gán track_id."""
    track_id: int
    max_len: int = 60
    class_name: Optional[str] = None
    points: Deque[Point] = field(default_factory=deque)
    frames: Deque[int] = field(default_factory=deque)
    hits: int = 0          # số lần được cập nhật (tuổi của track)
    first_frame: int = -1
    last_frame: int = -1

    def __post_init__(self) -> None:
        self.points = deque(maxlen=self.max_len)
        self.frames = deque(maxlen=self.max_len)

    @property
    def prev_point(self) -> Optional[Point]:
        """Điểm liền trước điểm hiện tại (None nếu chưa đủ 2 điểm)."""
        return self.points[-2] if len(self.points) >= 2 else None

    @property
    def curr_point(self) -> Optional[Point]:
        return self.points[-1] if self.points else None


class TrajectoryStore:
    """Kho lưu lịch sử mọi track đang hoạt động."""

    def __init__(self, max_len: int = 60, max_missing_frames: int = 90) -> None:
        self.max_len = max_len
        self.max_missing_frames = max_missing_frames
        self._tracks: Dict[int, TrackHistory] = {}

    def update(self, track_id: int, point: Point, frame_idx: int,
               class_name: Optional[str] = None) -> TrackHistory:
        """Thêm điểm mới cho track; tạo track mới nếu chưa có."""
        history = self._tracks.get(track_id)
        if history is None:
            history = TrackHistory(track_id=track_id, max_len=self.max_len,
                                   class_name=class_name, first_frame=frame_idx)
            self._tracks[track_id] = history
        history.points.append(point)
        history.frames.append(frame_idx)
        history.hits += 1
        history.last_frame = frame_idx
        if class_name is not None:
            history.class_name = class_name
        return history

    def get(self, track_id: int) -> Optional[TrackHistory]:
        return self._tracks.get(track_id)

    def prune(self, frame_idx: int) -> List[int]:
        """Xóa các track đã mất dấu quá max_missing_frames; trả về danh sách id đã xóa."""
        stale = [tid for tid, h in self._tracks.items()
                 if frame_idx - h.last_frame > self.max_missing_frames]
        for tid in stale:
            del self._tracks[tid]
        return stale

    def __len__(self) -> int:
        return len(self._tracks)
