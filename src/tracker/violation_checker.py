"""Bắt lỗi vượt đèn đỏ bằng hình học.

Một xe bị coi là vi phạm khi TẤT CẢ điều kiện sau cùng thỏa trong frame hiện tại:
    1) Đèn đang ĐỎ (hoặc VÀNG nếu bật violation_on_yellow). UNKNOWN thì không bao giờ vi phạm.
    2) Track đủ "tuổi" (min_track_age) để loại track nhiễu mới xuất hiện.
    3) Xe có dịch chuyển thực sự (>= min_move_px) để loại rung bbox khi xe đứng yên.
    4) Đoạn quỹ đạo [prev_point -> curr_point] cắt ĐOẠN vạch dừng AB
       đúng chiều violation_direction.
    5) Xe chưa bị ghi vi phạm trước đó (chống đếm trùng), trừ khi hết cooldown.
    6) Xe từng ở phía "trước vạch" cách vạch >= min_approach_px (lọc xe đang đứng
       sát vạch nhưng bbox rung qua lại làm điểm tiếp đất nhảy qua vạch).
"""

from dataclasses import dataclass
from typing import Dict, Optional

from src.traffic_light.classifier import LightState
from src.tracker.trajectory import TrackHistory
from src.utils.geometry import (NEG_TO_POS, POS_TO_NEG, Point, crossing_direction,
                                distance, side_of_line)

_DIRECTION_MAP = {
    "positive_to_negative": POS_TO_NEG,
    "negative_to_positive": NEG_TO_POS,
}


@dataclass(frozen=True)
class ViolationEvent:
    """Sự kiện vi phạm, đủ thông tin để lưu bằng chứng."""
    track_id: int
    frame_idx: int
    light_state: LightState
    prev_point: Point
    curr_point: Point
    class_name: Optional[str]


class ViolationChecker:
    def __init__(
        self,
        point_a: Point,
        point_b: Point,
        violation_direction: str = "positive_to_negative",
        violation_on_yellow: bool = False,
        min_track_age: int = 5,
        min_move_px: float = 3.0,
        cooldown_frames: int = 0,
        min_approach_px: float = 10.0,
    ) -> None:
        if violation_direction not in _DIRECTION_MAP:
            raise ValueError(f"violation_direction không hợp lệ: {violation_direction}")
        if point_a == point_b:
            raise ValueError("Hai đầu mút vạch dừng không được trùng nhau")
        self.a = point_a
        self.b = point_b
        self.expected = _DIRECTION_MAP[violation_direction]
        self.violation_on_yellow = violation_on_yellow
        self.min_track_age = min_track_age
        self.min_move_px = min_move_px
        self.cooldown_frames = cooldown_frames
        self.min_approach_px = min_approach_px
        # Độ dài vạch |AB|, dùng để đổi side_of_line() sang khoảng cách pixel
        self._line_len = distance(point_a, point_b)
        # Dấu của phía "trước vạch": với POS_TO_NEG thì xe xuất phát từ phía dương
        self._pre_sign = 1.0 if self.expected == POS_TO_NEG else -1.0
        # track_id -> frame_idx của lần vi phạm gần nhất
        self._last_violation: Dict[int, int] = {}

    @classmethod
    def from_config(cls, cfg) -> "ViolationChecker":
        """Tạo từ StopLineConfig (đã scale sang kích thước frame thực tế)."""
        return cls(cfg.point_a, cfg.point_b, cfg.violation_direction,
                   cfg.violation_on_yellow, cfg.min_track_age,
                   cfg.min_move_px, cfg.cooldown_frames, cfg.min_approach_px)

    @property
    def violated_ids(self):
        return set(self._last_violation)

    def reset(self) -> None:
        self._last_violation.clear()

    # ------------------------------------------------------------------
    def _light_forbids_crossing(self, state: LightState) -> bool:
        if state == LightState.RED:
            return True
        return self.violation_on_yellow and state == LightState.YELLOW

    def _in_cooldown(self, track_id: int, frame_idx: int) -> bool:
        last = self._last_violation.get(track_id)
        if last is None:
            return False
        if self.cooldown_frames == 0:
            return True  # mỗi track_id chỉ ghi 1 lần
        return frame_idx - last < self.cooldown_frames

    def _approached_from_afar(self, history: TrackHistory) -> bool:
        """True nếu trong quỹ đạo có điểm (trừ điểm hiện tại) nằm phía trước vạch
        và cách đường thẳng AB >= min_approach_px.

        Khoảng cách điểm-đến-đường-thẳng = |side(P)| / |AB|.
        """
        if self.min_approach_px <= 0:
            return True
        threshold = self.min_approach_px * self._line_len
        for p in list(history.points)[:-1]:
            if side_of_line(self.a, self.b, p) * self._pre_sign >= threshold:
                return True
        return False

    def check(self, history: TrackHistory, light_state: LightState,
              frame_idx: int) -> Optional[ViolationEvent]:
        """Kiểm tra một xe ở frame hiện tại; trả về ViolationEvent hoặc None."""
        if not self._light_forbids_crossing(light_state):
            return None
        if history.hits < self.min_track_age:
            return None

        prev_pt, curr_pt = history.prev_point, history.curr_point
        if prev_pt is None or curr_pt is None:
            return None
        if distance(prev_pt, curr_pt) < self.min_move_px:
            return None
        if self._in_cooldown(history.track_id, frame_idx):
            return None

        if crossing_direction(prev_pt, curr_pt, self.a, self.b) != self.expected:
            return None
        if not self._approached_from_afar(history):
            return None

        self._last_violation[history.track_id] = frame_idx
        return ViolationEvent(
            track_id=history.track_id,
            frame_idx=frame_idx,
            light_state=light_state,
            prev_point=prev_pt,
            curr_point=curr_pt,
            class_name=history.class_name,
        )
