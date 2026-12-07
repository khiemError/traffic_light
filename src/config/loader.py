"""Đọc và kiểm tra tính hợp lệ của file config.yaml.

Các phần đã được cấu trúc hóa thành dataclass (input, tracker, traffic_light,
stop_line). Các phần còn lại (OCR, lưu trữ, dashboard...) giữ nguyên dạng dict
trong `AppConfig.raw` để các module tương ứng tự đọc.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml

from src.utils.geometry import scale_point, scale_roi

Triple = Tuple[int, int, int]
HsvRange = Tuple[Triple, Triple]  # (lower, upper)

VALID_DIRECTIONS = ("positive_to_negative", "negative_to_positive")
REQUIRED_COLORS = ("red", "yellow", "green")


class ConfigError(ValueError):
    """Lỗi cấu hình không hợp lệ (báo rõ trường nào sai)."""


@dataclass(frozen=True)
class InputConfig:
    source: Union[str, int]
    reference_size: Tuple[int, int]
    resize_width: Optional[int]
    vid_stride: int
    fps_fallback: int


@dataclass(frozen=True)
class TrackerConfig:
    config_file: str
    max_trajectory_len: int
    max_missing_frames: int


@dataclass(frozen=True)
class TrafficLightConfig:
    roi: Tuple[int, int, int, int]
    smooth_window: int
    min_pixel_ratio: float
    min_brightness_v: int
    hsv: Dict[str, List[HsvRange]]


@dataclass(frozen=True)
class StopLineConfig:
    point_a: Tuple[float, float]
    point_b: Tuple[float, float]
    violation_direction: str
    violation_on_yellow: bool
    min_track_age: int
    min_move_px: float
    cooldown_frames: int
    min_approach_px: float = 10.0


@dataclass
class AppConfig:
    input: InputConfig
    tracker: TrackerConfig
    traffic_light: TrafficLightConfig
    stop_line: StopLineConfig
    raw: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def scaled_stop_line(self, frame_size: Tuple[int, int]) -> StopLineConfig:
        """Trả về StopLineConfig đã scale sang kích thước frame thực tế (rộng, cao)."""
        ref = self.input.reference_size
        a = scale_point(self.stop_line.point_a, ref, frame_size)
        b = scale_point(self.stop_line.point_b, ref, frame_size)
        return StopLineConfig(
            point_a=a, point_b=b,
            violation_direction=self.stop_line.violation_direction,
            violation_on_yellow=self.stop_line.violation_on_yellow,
            min_track_age=self.stop_line.min_track_age,
            min_move_px=self.stop_line.min_move_px,
            cooldown_frames=self.stop_line.cooldown_frames,
            min_approach_px=self.stop_line.min_approach_px,
        )

    def scaled_light_roi(self, frame_size: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """Trả về ROI đèn tín hiệu đã scale sang kích thước frame thực tế."""
        return scale_roi(self.traffic_light.roi, self.input.reference_size, frame_size)


# ----------------------------------------------------------------------
# Hàm tiện ích kiểm tra
# ----------------------------------------------------------------------
def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ConfigError(message)


def _section(raw: Dict[str, Any], name: str) -> Dict[str, Any]:
    _require(name in raw and isinstance(raw[name], dict),
             f"Thiếu hoặc sai kiểu mục '{name}' trong config")
    return raw[name]


def _pair(value: Any, name: str) -> Tuple[float, float]:
    _require(isinstance(value, (list, tuple)) and len(value) == 2,
             f"'{name}' phải là danh sách 2 số [x, y]")
    return (float(value[0]), float(value[1]))


def _triple(value: Any, name: str, h_max: int = 255) -> Triple:
    _require(isinstance(value, (list, tuple)) and len(value) == 3,
             f"'{name}' phải là danh sách 3 số [H, S, V]")
    h, s, v = (int(x) for x in value)
    _require(0 <= h <= h_max and 0 <= s <= 255 and 0 <= v <= 255,
             f"'{name}' ngoài miền HSV của OpenCV (H 0-179, S/V 0-255): {value}")
    return (h, s, v)


# ----------------------------------------------------------------------
# Parse từng mục
# ----------------------------------------------------------------------
def _parse_input(raw: Dict[str, Any]) -> InputConfig:
    sec = _section(raw, "input")
    ref = sec.get("reference_size")
    _require(isinstance(ref, (list, tuple)) and len(ref) == 2
             and all(int(x) > 0 for x in ref),
             "input.reference_size phải là [rộng, cao] với giá trị > 0")
    stride = int(sec.get("vid_stride", 1))
    _require(stride >= 1, "input.vid_stride phải >= 1")
    resize_width = sec.get("resize_width")
    _require(resize_width is None or int(resize_width) > 0,
             "input.resize_width phải là null hoặc số > 0")
    return InputConfig(
        source=sec.get("source", 0),
        reference_size=(int(ref[0]), int(ref[1])),
        resize_width=None if resize_width is None else int(resize_width),
        vid_stride=stride,
        fps_fallback=int(sec.get("fps_fallback", 25)),
    )


def _parse_tracker(raw: Dict[str, Any]) -> TrackerConfig:
    sec = _section(raw, "tracker")
    max_len = int(sec.get("max_trajectory_len", 60))
    _require(max_len >= 2, "tracker.max_trajectory_len phải >= 2")
    return TrackerConfig(
        config_file=str(sec.get("config_file", "bytetrack.yaml")),
        max_trajectory_len=max_len,
        max_missing_frames=int(sec.get("max_missing_frames", 90)),
    )


def _parse_traffic_light(raw: Dict[str, Any]) -> TrafficLightConfig:
    sec = _section(raw, "traffic_light")

    roi = sec.get("roi")
    _require(isinstance(roi, (list, tuple)) and len(roi) == 4,
             "traffic_light.roi phải là [x1, y1, x2, y2]")
    x1, y1, x2, y2 = (int(v) for v in roi)
    _require(x1 < x2 and y1 < y2, "traffic_light.roi phải có x1 < x2 và y1 < y2")

    window = int(sec.get("smooth_window", 7))
    _require(window >= 1, "traffic_light.smooth_window phải >= 1")
    ratio = float(sec.get("min_pixel_ratio", 0.04))
    _require(0.0 < ratio <= 1.0, "traffic_light.min_pixel_ratio phải thuộc (0, 1]")

    hsv_raw = sec.get("hsv")
    _require(isinstance(hsv_raw, dict), "Thiếu mục traffic_light.hsv")
    hsv: Dict[str, List[HsvRange]] = {}
    for color in REQUIRED_COLORS:
        ranges = hsv_raw.get(color)
        _require(isinstance(ranges, list) and len(ranges) >= 1,
                 f"traffic_light.hsv.{color} phải có ít nhất 1 khoảng lower/upper")
        parsed = []
        for i, item in enumerate(ranges):
            lower = _triple(item.get("lower"), f"hsv.{color}[{i}].lower", h_max=179)
            upper = _triple(item.get("upper"), f"hsv.{color}[{i}].upper", h_max=179)
            _require(all(lo <= up for lo, up in zip(lower, upper)),
                     f"hsv.{color}[{i}]: lower phải <= upper theo từng kênh")
            parsed.append((lower, upper))
        hsv[color] = parsed

    return TrafficLightConfig(
        roi=(x1, y1, x2, y2),
        smooth_window=window,
        min_pixel_ratio=ratio,
        min_brightness_v=int(sec.get("min_brightness_v", 120)),
        hsv=hsv,
    )


def _parse_stop_line(raw: Dict[str, Any]) -> StopLineConfig:
    sec = _section(raw, "stop_line")
    a = _pair(sec.get("point_a"), "stop_line.point_a")
    b = _pair(sec.get("point_b"), "stop_line.point_b")
    _require(a != b, "stop_line.point_a và point_b không được trùng nhau")
    direction = sec.get("violation_direction", "positive_to_negative")
    _require(direction in VALID_DIRECTIONS,
             f"stop_line.violation_direction phải thuộc {VALID_DIRECTIONS}")
    approach = float(sec.get("min_approach_px", 10))
    _require(approach >= 0, "stop_line.min_approach_px phải >= 0")
    return StopLineConfig(
        point_a=a,
        point_b=b,
        violation_direction=direction,
        violation_on_yellow=bool(sec.get("violation_on_yellow", False)),
        min_track_age=int(sec.get("min_track_age", 5)),
        min_move_px=float(sec.get("min_move_px", 3)),
        cooldown_frames=int(sec.get("cooldown_frames", 0)),
        min_approach_px=approach,
    )


# ----------------------------------------------------------------------
def load_config(path: Union[str, Path] = "config/config.yaml") -> AppConfig:
    """Đọc file YAML, kiểm tra hợp lệ và trả về AppConfig."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Không tìm thấy file cấu hình: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ConfigError("File cấu hình rỗng hoặc sai định dạng YAML")

    return AppConfig(
        input=_parse_input(raw),
        tracker=_parse_tracker(raw),
        traffic_light=_parse_traffic_light(raw),
        stop_line=_parse_stop_line(raw),
        raw=raw,
    )
