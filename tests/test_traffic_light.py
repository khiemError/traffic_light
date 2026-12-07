"""Kiểm thử nhận diện đèn bằng HSV và bộ lọc làm mượt, dùng ảnh tổng hợp."""

import cv2
import numpy as np
import pytest

from src.config.loader import load_config
from src.traffic_light.classifier import LightState, TrafficLightClassifier
from src.traffic_light.state_filter import LightStateFilter

# Màu BGR thuần
RED_BGR = (0, 0, 255)
YELLOW_BGR = (0, 255, 255)
GREEN_BGR = (0, 255, 0)


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/config.yaml")


@pytest.fixture()
def classifier(cfg):
    return TrafficLightClassifier.from_config(cfg.traffic_light, cfg.input.reference_size)


def make_frame(color_bgr=None, size=(1280, 720), roi=(1020, 60, 1060, 160)):
    """Tạo frame nền xám tối, vẽ hình tròn sáng vào giữa ROI nếu có màu."""
    w, h = size
    frame = np.full((h, w, 3), 40, dtype=np.uint8)
    if color_bgr is not None:
        x1, y1, x2, y2 = roi
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        radius = (x2 - x1) // 2 - 2
        cv2.circle(frame, center, radius, color_bgr, thickness=-1)
    return frame


@pytest.mark.parametrize("color, expected", [
    (RED_BGR, LightState.RED),
    (YELLOW_BGR, LightState.YELLOW),
    (GREEN_BGR, LightState.GREEN),
    (None, LightState.UNKNOWN),
])
def test_classify_basic_colors(classifier, color, expected):
    assert classifier.classify(make_frame(color)).state == expected


def test_red_wraps_hue_near_180(classifier):
    # Đỏ hơi ngả hồng/tím: Hue ~ 175 (khoảng thứ hai của màu đỏ)
    hsv = np.uint8([[[175, 230, 230]]])
    bgr = tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
    assert classifier.classify(make_frame(bgr)).state == LightState.RED


def test_dim_light_is_unknown(classifier):
    # Đèn rất tối (V thấp) không được coi là đang sáng
    assert classifier.classify(make_frame((0, 0, 60))).state == LightState.UNKNOWN


def test_roi_scales_with_smaller_frame(classifier):
    # Frame 640x360 (một nửa kích thước tham chiếu); ROI phải tự scale
    frame = make_frame(RED_BGR, size=(640, 360), roi=(510, 30, 530, 80))
    assert classifier.classify(frame).state == LightState.RED


def test_roi_outside_frame_returns_unknown(cfg):
    clf = TrafficLightClassifier(roi=(5000, 5000, 5100, 5100),
                                 hsv_ranges=cfg.traffic_light.hsv)
    assert clf.classify(make_frame(RED_BGR)).state == LightState.UNKNOWN


# ----------------------------- LightStateFilter -----------------------------
def test_filter_suppresses_single_frame_glitch():
    f = LightStateFilter(window=5)
    for _ in range(4):
        f.update(LightState.RED)
    assert f.update(LightState.GREEN) == LightState.RED  # 1 frame nhiễu bị bỏ qua


def test_filter_switches_after_majority():
    f = LightStateFilter(window=5)
    for _ in range(5):
        f.update(LightState.RED)
    states = [f.update(LightState.GREEN) for _ in range(3)]
    assert states[-1] == LightState.GREEN


def test_filter_ignores_brief_unknown():
    f = LightStateFilter(window=5)
    for _ in range(3):
        f.update(LightState.RED)
    assert f.update(LightState.UNKNOWN) == LightState.RED


def test_filter_all_unknown_is_unknown():
    f = LightStateFilter(window=3)
    for _ in range(3):
        result = f.update(LightState.UNKNOWN)
    assert result == LightState.UNKNOWN


def test_filter_tie_keeps_stable_state():
    f = LightStateFilter(window=4)
    for s in (LightState.RED, LightState.RED, LightState.GREEN):
        f.update(s)
    # RED=2, GREEN=2 -> hòa, giữ RED
    assert f.update(LightState.GREEN) == LightState.RED
