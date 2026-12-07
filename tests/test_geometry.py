"""Kiểm thử hàm hình học: giao điểm quỹ đạo với vạch dừng."""

import pytest

from src.utils.geometry import (NEG_TO_POS, NO_CROSSING, POS_TO_NEG, bottom_center,
                                crossing_direction, distance, scale_point, scale_roi,
                                segments_intersect, side_of_line)

# Vạch dừng nằm ngang tại y = 100, từ x = 0 đến x = 200.
# side(P) = 200 * (Py - 100) -> dương khi P nằm dưới vạch (y > 100) trong tọa độ ảnh.
A, B = (0.0, 100.0), (200.0, 100.0)


def test_side_of_line_sign():
    assert side_of_line(A, B, (50, 150)) > 0   # phía dưới vạch (y lớn hơn)
    assert side_of_line(A, B, (50, 50)) < 0    # phía trên vạch
    assert side_of_line(A, B, (50, 100)) == 0  # nằm đúng trên vạch


def test_vehicle_moving_up_crosses_pos_to_neg():
    # Xe đi từ dưới lên (y giảm) và cắt qua vạch giữa đoạn AB
    assert crossing_direction((100, 120), (100, 80), A, B) == POS_TO_NEG


def test_vehicle_moving_down_crosses_neg_to_pos():
    assert crossing_direction((100, 80), (100, 120), A, B) == NEG_TO_POS


def test_no_crossing_same_side():
    assert crossing_direction((100, 150), (100, 130), A, B) == NO_CROSSING
    assert crossing_direction((100, 50), (100, 70), A, B) == NO_CROSSING


def test_crossing_extended_line_outside_segment_is_ignored():
    # Cắt đường thẳng kéo dài của vạch nhưng x = 300 nằm ngoài đoạn AB (0..200)
    assert crossing_direction((300, 120), (300, 80), A, B) == NO_CROSSING
    assert not segments_intersect((300, 120), (300, 80), A, B)


def test_diagonal_crossing_inside_segment():
    assert crossing_direction((50, 130), (150, 70), A, B) == POS_TO_NEG


def test_diagonal_path_that_misses_segment_end():
    # Đường chéo cắt đường thẳng kéo dài tại x = 250 (ngoài đoạn)
    assert crossing_direction((220, 130), (280, 70), A, B) == NO_CROSSING


def test_point_exactly_on_line_counts_once():
    # Quy ước 0 -> phía âm: đi từ dương xuống đúng vạch là tính cắt,
    # bước tiếp theo (đã ở phía âm) không được cắt lần nữa
    assert crossing_direction((100, 120), (100, 100), A, B) == POS_TO_NEG
    assert crossing_direction((100, 100), (100, 80), A, B) == NO_CROSSING


def test_works_with_slanted_stop_line():
    a, b = (0.0, 0.0), (100.0, 50.0)  # vạch nghiêng
    assert crossing_direction((50, 60), (50, 0), a, b) != NO_CROSSING
    assert crossing_direction((50, 60), (50, 40), a, b) == NO_CROSSING  # vẫn ở dưới vạch


def test_stationary_point_never_crosses():
    assert crossing_direction((100, 120), (100, 120), A, B) == NO_CROSSING


def test_bottom_center():
    assert bottom_center([10, 20, 50, 80]) == (30.0, 80.0)


def test_distance():
    assert distance((0, 0), (3, 4)) == pytest.approx(5.0)


def test_scale_point_and_roi():
    assert scale_point((100, 50), (1280, 720), (640, 360)) == (50.0, 25.0)
    assert scale_roi([1020, 60, 1060, 160], (1280, 720), (640, 360)) == (510, 30, 530, 80)
