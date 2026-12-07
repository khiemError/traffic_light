"""Kiểm thử đọc và kiểm tra hợp lệ file cấu hình."""

import copy

import pytest
import yaml

from src.config.loader import ConfigError, load_config


@pytest.fixture(scope="module")
def raw():
    with open("config/config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_cfg(tmp_path, data):
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_default_config_loads():
    cfg = load_config("config/config.yaml")
    assert cfg.input.reference_size == (1280, 720)
    assert cfg.traffic_light.roi == (1020, 60, 1060, 160)
    assert len(cfg.traffic_light.hsv["red"]) == 2        # đỏ có 2 khoảng Hue
    assert cfg.stop_line.violation_direction == "positive_to_negative"
    assert "ocr" in cfg.raw                              # phần chưa cấu trúc hóa vẫn còn trong raw


def test_scaling_to_frame_size():
    cfg = load_config("config/config.yaml")
    line = cfg.scaled_stop_line((640, 360))
    assert line.point_a == (90.0, 260.0) and line.point_b == (550.0, 270.0)
    assert cfg.scaled_light_roi((640, 360)) == (510, 30, 530, 80)


def test_missing_file():
    with pytest.raises(ConfigError):
        load_config("khong_ton_tai.yaml")


@pytest.mark.parametrize("mutate, message", [
    (lambda c: c["stop_line"].update(point_b=c["stop_line"]["point_a"]), "trùng"),
    (lambda c: c["stop_line"].update(violation_direction="up"), "violation_direction"),
    (lambda c: c["traffic_light"].update(roi=[100, 100, 50, 50]), "roi"),
    (lambda c: c["traffic_light"]["hsv"].pop("green"), "green"),
    (lambda c: c["traffic_light"]["hsv"]["red"][0].update(upper=[200, 255, 255]), "HSV"),
    (lambda c: c["input"].update(reference_size=[0, 720]), "reference_size"),
    (lambda c: c["input"].update(vid_stride=0), "vid_stride"),
    (lambda c: c["stop_line"].update(min_approach_px=-1), "min_approach_px"),
    (lambda c: c.pop("traffic_light"), "traffic_light"),
])
def test_invalid_configs_raise(tmp_path, raw, mutate, message):
    data = copy.deepcopy(raw)
    mutate(data)
    with pytest.raises(ConfigError, match=message):
        load_config(write_cfg(tmp_path, data))
