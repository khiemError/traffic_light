"""Kiểm thử logic bắt lỗi vượt đèn đỏ trên quỹ đạo mô phỏng."""

import pytest

from src.traffic_light.classifier import LightState
from src.tracker.trajectory import TrajectoryStore
from src.tracker.violation_checker import ViolationChecker

A, B = (0.0, 100.0), (200.0, 100.0)  # vạch ngang y = 100


def make_checker(**kwargs):
    params = dict(point_a=A, point_b=B, violation_direction="positive_to_negative",
                  min_track_age=3, min_move_px=3.0)
    params.update(kwargs)
    return ViolationChecker(**params)


def run(checker, ys, light, x=100.0, track_id=1, start_frame=0, store=None):
    """Đưa lần lượt các giá trị y vào checker; trả về danh sách sự kiện vi phạm."""
    store = store or TrajectoryStore()
    events = []
    for i, y in enumerate(ys):
        frame = start_frame + i
        history = store.update(track_id, (x, y), frame, "car")
        lights = light[i] if isinstance(light, list) else light
        ev = checker.check(history, lights, frame)
        if ev:
            events.append(ev)
    return events


# Xe chạy từ dưới lên: y giảm dần, cắt vạch y = 100 giữa 108 -> 96
APPROACH = [140, 130, 120, 108, 96, 84]


def test_red_light_crossing_is_violation():
    events = run(make_checker(), APPROACH, LightState.RED)
    assert len(events) == 1
    assert events[0].track_id == 1 and events[0].class_name == "car"
    assert events[0].prev_point[1] == 108 and events[0].curr_point[1] == 96


def test_green_light_crossing_is_not_violation():
    assert run(make_checker(), APPROACH, LightState.GREEN) == []


def test_unknown_light_never_violates():
    assert run(make_checker(), APPROACH, LightState.UNKNOWN) == []


def test_yellow_depends_on_flag():
    assert run(make_checker(), APPROACH, LightState.YELLOW) == []
    assert len(run(make_checker(violation_on_yellow=True), APPROACH, LightState.YELLOW)) == 1


def test_light_turning_red_after_crossing_is_not_violation():
    # Xe qua vạch lúc đèn còn xanh (frame 4), đèn đỏ sau đó -> không vi phạm
    lights = [LightState.GREEN] * 5 + [LightState.RED]
    assert run(make_checker(), APPROACH, lights) == []


def test_wrong_direction_is_ignored():
    # Xe đi ngược (từ trên xuống) khi đèn đỏ -> không phải hướng vi phạm
    assert run(make_checker(), list(reversed(APPROACH)), LightState.RED) == []
    ev = run(make_checker(violation_direction="negative_to_positive"),
             list(reversed(APPROACH)), LightState.RED)
    assert len(ev) == 1


def test_crossing_outside_line_extent_is_ignored():
    assert run(make_checker(), APPROACH, LightState.RED, x=300.0) == []


def test_young_track_is_ignored():
    # Track mới xuất hiện sát vạch: chỉ có 2 lần cập nhật (< min_track_age=3)
    assert run(make_checker(), [108, 96], LightState.RED) == []


def test_jitter_below_min_move_is_ignored():
    # Xe đứng yên sát vạch, bbox rung 2px qua lại -> bị lọc bởi min_move_px
    assert run(make_checker(), [102, 102, 102, 102, 98, 98], LightState.RED) == []


def test_min_approach_can_be_disabled_and_blocks_jitter_only_when_enabled():
    jitter = [102, 102, 102, 102, 98, 98]
    assert run(make_checker(min_approach_px=0), jitter, LightState.RED) != []
    assert run(make_checker(min_approach_px=10), jitter, LightState.RED) == []


def test_vehicle_that_stopped_then_drives_through_is_violation():
    # Dừng cách vạch 20px một lúc rồi mới vượt khi đèn vẫn đỏ -> vẫn là vi phạm
    ys = [140, 130, 120, 120, 120, 120, 108, 96]
    assert len(run(make_checker(), ys, LightState.RED)) == 1


def test_each_track_reported_once():
    checker = make_checker()
    store = TrajectoryStore()
    ev = run(checker, APPROACH, LightState.RED, store=store)
    # Cùng track quay lại cắt vạch lần nữa (cooldown_frames = 0) -> không ghi lại
    ev += run(checker, [96, 108, 120, 108, 96], LightState.RED, start_frame=10, store=store)
    assert len(ev) == 1
    assert 1 in checker.violated_ids


def test_cooldown_allows_second_violation():
    checker = make_checker(cooldown_frames=5)
    store = TrajectoryStore()
    ev = run(checker, APPROACH, LightState.RED, store=store)
    ev += run(checker, [120, 108, 96], [LightState.RED] * 3, start_frame=50, store=store)
    # Quay đầu cắt vạch ngược chiều không tính; thêm lượt cắt đúng chiều sau cooldown
    ev += run(checker, [130, 120, 108, 96], LightState.RED, start_frame=100, store=store)
    assert len(ev) >= 2


def test_two_vehicles_tracked_independently():
    checker = make_checker()
    store = TrajectoryStore()
    ev1 = run(checker, APPROACH, LightState.RED, track_id=1, x=50.0, store=store)
    ev2 = run(checker, APPROACH, LightState.RED, track_id=2, x=150.0, store=store)
    assert len(ev1) == 1 and len(ev2) == 1
    assert checker.violated_ids == {1, 2}


def test_invalid_arguments():
    with pytest.raises(ValueError):
        make_checker(violation_direction="sideways")
    with pytest.raises(ValueError):
        ViolationChecker(A, A)


def test_trajectory_prune_and_max_len():
    store = TrajectoryStore(max_len=5, max_missing_frames=10)
    for f in range(8):
        store.update(7, (0.0, float(f)), f)
    assert len(store.get(7).points) == 5 and store.get(7).hits == 8
    store.update(8, (0.0, 0.0), 100)
    assert store.prune(100) == [7]
    assert store.get(7) is None and store.get(8) is not None
