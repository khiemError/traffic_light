"""Làm mượt trạng thái đèn theo thời gian (chống nhấp nháy / nhiễu từng frame)."""

from collections import Counter, deque
from typing import Deque

from src.traffic_light.classifier import LightState


class LightStateFilter:
    """Bỏ phiếu đa số trên `window` kết quả gần nhất.

    - Phiếu UNKNOWN bị bỏ qua nếu còn phiếu của màu khác (đèn bị che thoáng qua
      không làm mất trạng thái).
    - Hòa phiếu: ưu tiên giữ trạng thái ổn định hiện tại; nếu không có thì
      lấy màu xuất hiện gần nhất.
    - Nếu toàn bộ cửa sổ là UNKNOWN thì trả về UNKNOWN. Khi đó hệ thống
      không được phép kết luận vi phạm (an toàn, tránh phạt oan).
    """

    def __init__(self, window: int = 7) -> None:
        if window < 1:
            raise ValueError("window phải >= 1")
        self._history: Deque[LightState] = deque(maxlen=window)
        self._stable: LightState = LightState.UNKNOWN

    @property
    def stable_state(self) -> LightState:
        return self._stable

    def reset(self) -> None:
        self._history.clear()
        self._stable = LightState.UNKNOWN

    def update(self, raw_state: LightState) -> LightState:
        """Nhận trạng thái thô của frame hiện tại, trả về trạng thái đã làm mượt."""
        self._history.append(raw_state)

        votes = Counter(s for s in self._history if s != LightState.UNKNOWN)
        if not votes:
            self._stable = LightState.UNKNOWN
            return self._stable

        top = max(votes.values())
        candidates = {s for s, c in votes.items() if c == top}

        if self._stable in candidates:
            return self._stable  # hòa phiếu: giữ nguyên trạng thái cũ cho ổn định

        # Chọn ứng viên xuất hiện gần nhất trong lịch sử
        for state in reversed(self._history):
            if state in candidates:
                self._stable = state
                break
        return self._stable
