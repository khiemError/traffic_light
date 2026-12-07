"""Nhận diện trạng thái đèn giao thông bằng không gian màu HSV.

Quy trình:
    1) Cắt vùng ROI chứa đèn từ frame (tọa độ tự scale theo kích thước frame).
    2) Làm mờ nhẹ để giảm nhiễu hạt, chuyển BGR -> HSV.
    3) Với mỗi màu (đỏ/vàng/xanh): tạo mặt nạ bằng cv2.inRange, hợp các khoảng
       (đỏ có 2 khoảng vì Hue vòng quanh 0/180), rồi chỉ giữ pixel đủ sáng (V >= ngưỡng).
    4) Tỉ lệ pixel = số pixel mặt nạ / diện tích ROI.
    5) Chọn màu có tỉ lệ lớn nhất; nếu dưới ngưỡng min_pixel_ratio -> UNKNOWN.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from src.utils.geometry import scale_roi

HsvRange = Tuple[Tuple[int, int, int], Tuple[int, int, int]]


class LightState(str, Enum):
    """Trạng thái đèn tín hiệu."""
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class LightResult:
    """Kết quả phân loại một frame: trạng thái và tỉ lệ pixel từng màu (để debug)."""
    state: LightState
    ratios: Dict[str, float]


class TrafficLightClassifier:
    def __init__(
        self,
        roi: Sequence[int],
        hsv_ranges: Dict[str, List[HsvRange]],
        min_pixel_ratio: float = 0.04,
        min_brightness_v: int = 120,
        reference_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        """
        Args:
            roi: [x1, y1, x2, y2] vùng đèn, tính trên khung reference_size.
            hsv_ranges: {"red": [(lower, upper), ...], "yellow": [...], "green": [...]}.
            min_pixel_ratio: tỉ lệ pixel tối thiểu để coi là đèn đang sáng.
            min_brightness_v: ngưỡng độ sáng V tối thiểu (loại đèn tắt / nền tối).
            reference_size: (rộng, cao) của khung tham chiếu. None = ROI đã là
                tọa độ thật trên frame, không scale.
        """
        self.roi = tuple(int(v) for v in roi)
        self.hsv_ranges = hsv_ranges
        self.min_pixel_ratio = min_pixel_ratio
        self.min_brightness_v = min_brightness_v
        self.reference_size = reference_size

    # ------------------------------------------------------------------
    def _roi_on_frame(self, frame_w: int, frame_h: int) -> Tuple[int, int, int, int]:
        """Scale ROI sang kích thước frame và kẹp (clip) vào trong biên ảnh."""
        if self.reference_size is not None:
            x1, y1, x2, y2 = scale_roi(self.roi, self.reference_size, (frame_w, frame_h))
        else:
            x1, y1, x2, y2 = self.roi
        x1, x2 = max(0, x1), min(frame_w, x2)
        y1, y2 = max(0, y1), min(frame_h, y2)
        return x1, y1, x2, y2

    def crop_roi(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Cắt vùng ROI của đèn (dùng cho cả hiển thị debug)."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = self._roi_on_frame(w, h)
        return frame_bgr[y1:y2, x1:x2]

    # ------------------------------------------------------------------
    def classify(self, frame_bgr: np.ndarray) -> LightResult:
        """Phân loại trạng thái đèn trong frame BGR."""
        empty = {"red": 0.0, "yellow": 0.0, "green": 0.0}
        crop = self.crop_roi(frame_bgr)
        if crop.size == 0:  # ROI nằm ngoài ảnh
            return LightResult(LightState.UNKNOWN, empty)

        # Làm mờ nhẹ để giảm nhiễu nén video, rồi sang HSV
        blurred = cv2.GaussianBlur(crop, (3, 3), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # Mặt nạ độ sáng: chỉ xét pixel đủ sáng (đèn đang bật)
        bright = hsv[:, :, 2] >= self.min_brightness_v
        area = float(crop.shape[0] * crop.shape[1])

        ratios: Dict[str, float] = {}
        for color in ("red", "yellow", "green"):
            mask = np.zeros(crop.shape[:2], dtype=np.uint8)
            for lower, upper in self.hsv_ranges[color]:
                mask |= cv2.inRange(hsv, np.array(lower, dtype=np.uint8),
                                    np.array(upper, dtype=np.uint8))
            mask = mask.astype(bool) & bright
            ratios[color] = float(np.count_nonzero(mask)) / area

        best_color = max(ratios, key=ratios.get)
        if ratios[best_color] < self.min_pixel_ratio:
            return LightResult(LightState.UNKNOWN, ratios)
        return LightResult(LightState(best_color.upper()), ratios)

    @classmethod
    def from_config(cls, cfg, reference_size: Tuple[int, int]) -> "TrafficLightClassifier":
        """Tạo từ TrafficLightConfig (src.config.loader)."""
        return cls(
            roi=cfg.roi,
            hsv_ranges=cfg.hsv,
            min_pixel_ratio=cfg.min_pixel_ratio,
            min_brightness_v=cfg.min_brightness_v,
            reference_size=reference_size,
        )
