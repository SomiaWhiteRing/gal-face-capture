from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_OFFSET_STEP = 0.02
DEFAULT_SCALE_STEP = 0.1
MIN_SCALE = 1.0
MAX_SCALE = 6.0
MIN_OFFSET = -1.0
MAX_OFFSET = 1.0


@dataclass(slots=True)
class CropSettings:
    scale: float
    offset_x: float
    offset_y: float


def resolve_debug_multiplier(*, shift_pressed: bool, ctrl_pressed: bool) -> float:
    if shift_pressed:
        return 5.0
    if ctrl_pressed:
        return 0.5
    return 1.0


def apply_debug_adjustment(
    settings: CropSettings,
    action: str,
    *,
    shift_pressed: bool = False,
    ctrl_pressed: bool = False,
) -> CropSettings:
    multiplier = resolve_debug_multiplier(
        shift_pressed=shift_pressed,
        ctrl_pressed=ctrl_pressed,
    )
    offset_step = DEFAULT_OFFSET_STEP * multiplier
    scale_step = DEFAULT_SCALE_STEP * multiplier

    scale = settings.scale
    offset_x = settings.offset_x
    offset_y = settings.offset_y

    if action == "left":
        offset_x -= offset_step
    elif action == "right":
        offset_x += offset_step
    elif action == "up":
        offset_y -= offset_step
    elif action == "down":
        offset_y += offset_step
    elif action == "pageup":
        scale += scale_step
    elif action == "pagedown":
        scale -= scale_step
    else:
        raise ValueError(f"Unsupported debug action: {action}")

    return CropSettings(
        scale=round(clamp(scale, MIN_SCALE, MAX_SCALE), 4),
        offset_x=round(clamp(offset_x, MIN_OFFSET, MAX_OFFSET), 4),
        offset_y=round(clamp(offset_y, MIN_OFFSET, MAX_OFFSET), 4),
    )


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(value, maximum))


def format_crop_settings(settings: CropSettings) -> str:
    return (
        f"scale={settings.scale:.3f}, "
        f"offset_x={settings.offset_x:.3f}, "
        f"offset_y={settings.offset_y:.3f}"
    )


def update_crop_config(config_data: dict[str, Any], settings: CropSettings) -> None:
    crop = config_data.setdefault("crop", {})
    crop["scale"] = settings.scale
    crop["offset_x"] = settings.offset_x
    crop["offset_y"] = settings.offset_y


def write_config_file(config_path: Path, config_data: dict[str, Any]) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = dump_toml(config_data)

    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="\n",
        dir=config_path.parent,
        delete=False,
        prefix=f"{config_path.stem}.",
        suffix=".tmp",
    ) as temp_file:
        temp_file.write(rendered)
        temp_name = temp_file.name

    os.replace(temp_name, config_path)


def dump_toml(data: dict[str, Any]) -> str:
    lines = _dump_table(data)
    return "\n".join(lines).rstrip() + "\n"


def _dump_table(data: dict[str, Any], path: tuple[str, ...] = ()) -> list[str]:
    lines: list[str] = []

    if path:
        lines.append(f"[{'.'.join(path)}]")

    nested_items: list[tuple[str, dict[str, Any]]] = []
    for key, value in data.items():
        if isinstance(value, dict):
            nested_items.append((key, value))
            continue
        lines.append(f"{key} = {format_toml_value(value)}")

    for index, (key, value) in enumerate(nested_items):
        if lines:
            lines.append("")
        lines.extend(_dump_table(value, (*path, key)))
        if index != len(nested_items) - 1:
            lines.append("")

    return lines


def format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(format_toml_value(item) for item in value) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(value)!r}")
