from pathlib import Path

import tomllib

from runtime_config import (
    CropSettings,
    apply_debug_adjustment,
    format_crop_settings,
    update_crop_config,
    write_config_file,
)


def test_adjustment_mapping_uses_expected_axes() -> None:
    settings = CropSettings(scale=2.2, offset_x=0.0, offset_y=0.0)

    assert apply_debug_adjustment(settings, "left").offset_x == -0.02
    assert apply_debug_adjustment(settings, "right").offset_x == 0.02
    assert apply_debug_adjustment(settings, "up").offset_y == -0.02
    assert apply_debug_adjustment(settings, "down").offset_y == 0.02
    assert apply_debug_adjustment(settings, "pageup").scale == 2.3
    assert apply_debug_adjustment(settings, "pagedown").scale == 2.1


def test_shift_overrides_ctrl_for_large_step() -> None:
    settings = CropSettings(scale=2.2, offset_x=0.0, offset_y=0.0)

    updated = apply_debug_adjustment(
        settings,
        "right",
        shift_pressed=True,
        ctrl_pressed=True,
    )

    assert updated.offset_x == 0.1


def test_ctrl_uses_half_step() -> None:
    settings = CropSettings(scale=2.2, offset_x=0.0, offset_y=0.0)

    updated = apply_debug_adjustment(
        settings,
        "pageup",
        ctrl_pressed=True,
    )

    assert updated.scale == 2.25


def test_adjustment_clamps_scale_and_offsets() -> None:
    min_scale = CropSettings(scale=1.0, offset_x=-1.0, offset_y=-1.0)
    max_scale = CropSettings(scale=6.0, offset_x=1.0, offset_y=1.0)

    assert apply_debug_adjustment(min_scale, "pagedown").scale == 1.0
    assert apply_debug_adjustment(max_scale, "pageup").scale == 6.0
    assert apply_debug_adjustment(min_scale, "left").offset_x == -1.0
    assert apply_debug_adjustment(max_scale, "right").offset_x == 1.0
    assert apply_debug_adjustment(min_scale, "up").offset_y == -1.0
    assert apply_debug_adjustment(max_scale, "down").offset_y == 1.0


def test_write_config_file_updates_crop_values_in_existing_file(tmp_path: Path) -> None:
    config_data = {
        "hotkey": "num 5",
        "obs": {
            "host": "127.0.0.1",
            "port": 4455,
            "password": "",
            "timeout_seconds": 3.0,
        },
        "crop": {"scale": 2.2, "offset_x": 0.0, "offset_y": 0.0},
        "output": {"dir": "captures", "size": 180, "failed_dir": "captures/_failed"},
        "assets": {"anime_face_cascade": "assets/lbpcascade_animeface.xml"},
    }
    config_path = tmp_path / "config.toml"
    write_config_file(config_path, config_data)

    update_crop_config(
        config_data,
        CropSettings(scale=2.8, offset_x=0.12, offset_y=-0.08),
    )
    write_config_file(config_path, config_data)

    with config_path.open("rb") as file:
        loaded = tomllib.load(file)

    assert loaded["crop"] == {
        "scale": 2.8,
        "offset_x": 0.12,
        "offset_y": -0.08,
    }


def test_write_config_file_creates_missing_default_config(tmp_path: Path) -> None:
    config_path = tmp_path / "config.toml"
    config_data = {
        "hotkey": "num 5",
        "crop": {"scale": 2.2, "offset_x": 0.0, "offset_y": 0.0},
    }

    write_config_file(config_path, config_data)

    assert config_path.exists()
    with config_path.open("rb") as file:
        loaded = tomllib.load(file)
    assert loaded["crop"]["scale"] == 2.2


def test_format_crop_settings_is_console_friendly() -> None:
    settings = CropSettings(scale=2.2, offset_x=0.1, offset_y=-0.2)

    assert format_crop_settings(settings) == "scale=2.200, offset_x=0.100, offset_y=-0.200"
