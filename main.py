from __future__ import annotations

import argparse
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import keyboard

from anime_face_detector import (
    AnimeFaceDetector,
    DetectorSettings,
    FaceBox,
    YoloAnimeFaceDetector,
    YoloDetectorSettings,
)
from cropper import (
    build_timestamped_path,
    compute_square_crop,
    crop_square,
    resize_to_square,
    save_png,
)
from debug_preview import (
    DEBUG_PREVIEW_WINDOW_NAME,
    build_debug_preview_frame,
    build_preview_message_frame,
    fit_preview_frame,
)
from obs_capture import ObsConnectionConfig, ObsProgramCapture
from runtime_config import (
    CropSettings,
    apply_debug_adjustment,
    format_crop_settings,
    update_crop_config,
    write_config_file,
)

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


DEFAULT_CONFIG: dict[str, Any] = {
    "hotkey": "num 5",
    "obs": {
        "host": "127.0.0.1",
        "port": 4455,
        "password": "",
        "timeout_seconds": 3.0,
    },
    "crop": {
        "scale": 2.2,
        "offset_x": 0.0,
        "offset_y": 0.0,
    },
    "output": {
        "dir": "captures",
        "size": 180,
        "failed_dir": "captures/_failed",
    },
    "assets": {
        "anime_face_model": "assets/yolov8x6_animeface.pt",
        "anime_face_cascade": "assets/lbpcascade_animeface.xml",
    },
    "detector": {
        "backend": "yolo",
        "confidence": 0.35,
        "iou": 0.5,
        "image_size": 960,
        "preview_image_size": 640,
        "device": "cuda:0",
        "fallback_to_cascade": True,
    },
}


DEBUG_PREVIEW_REFRESH_SECONDS = 0.12


@dataclass(slots=True)
class AppConfig:
    config_path: Path
    config_data: dict[str, Any]
    hotkey: str
    obs: ObsConnectionConfig
    crop_scale: float
    crop_offset_x: float
    crop_offset_y: float
    output_dir: Path
    output_size: int
    failed_dir: Path
    detector_backend: str
    model_path: Path
    cascade_path: Path
    detector_confidence: float
    detector_iou: float
    detector_image_size: int
    detector_preview_image_size: int
    detector_device: str | None
    fallback_to_cascade: bool


class FaceCaptureApp:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._busy = threading.Lock()
        self._config_lock = threading.Lock()
        self._capture_lock = threading.Lock()
        self._detector_lock = threading.Lock()
        self._preview_detector_lock = threading.Lock()
        self._capture = ObsProgramCapture(config.obs)
        self._detector = build_detector(config, fast=False)
        self._preview_detector = build_detector(config, fast=True)
        self._debug_enabled = False
        self._debug_hotkeys: list[int] = []
        self._preview_lock = threading.Lock()
        self._preview_frame = None
        self._preview_scene_name = ""
        self._preview_face_box: FaceBox | None = None
        self._preview_face_boxes: list[FaceBox] = []
        self._selected_face_index = 0
        self._preview_status_message: str | None = None
        self._preview_needs_redraw = False
        self._preview_next_refresh_at = 0.0
        self._preview_refresh_in_progress = False

    def close(self) -> None:
        self._unregister_debug_hotkeys()
        self._close_preview_window()
        self._capture.close()

    def run_once(self) -> bool:
        if not self._busy.acquire(blocking=False):
            print("Capture already in progress, ignoring request.")
            return False
        try:
            return self._capture_and_save()
        finally:
            self._busy.release()

    def run_hotkey_loop(self) -> None:
        print(f"Listening for hotkey: {self._config.hotkey}")
        print("Press Numpad0 to toggle debug mode.")
        print("Press Ctrl+C to exit.")
        keyboard.add_hotkey(self._config.hotkey, self._handle_hotkey)
        keyboard.add_hotkey("num 0", self._toggle_debug_mode, suppress=True)
        try:
            while True:
                self._tick_debug_preview()
                time.sleep(0.03)
        finally:
            keyboard.clear_all_hotkeys()
            self._debug_hotkeys.clear()
            self._debug_enabled = False
            self._close_preview_window()

    def _handle_hotkey(self) -> None:
        if not self._busy.acquire(blocking=False):
            print("Capture already in progress, ignoring hotkey.")
            return
        worker = threading.Thread(target=self._capture_worker, daemon=True)
        worker.start()

    def _capture_worker(self) -> None:
        try:
            self._capture_and_save()
        finally:
            self._busy.release()

    def _capture_and_save(self) -> bool:
        try:
            scene_name, frame = self._capture_program_frame()
            face_box = self._detect_largest_face(frame)
            if face_box is None:
                failed_path = build_timestamped_path(self._config.failed_dir)
                save_png(frame, failed_path)
                print(
                    "No anime face detected."
                    f" Saved raw frame from scene '{scene_name}' to {failed_path}"
                )
                return False

            crop_settings = self._get_crop_settings()
            square_crop = compute_square_crop(
                frame.shape,
                face_box,
                scale=crop_settings.scale,
                offset_x=crop_settings.offset_x,
                offset_y=crop_settings.offset_y,
            )
            cropped = crop_square(frame, square_crop)
            resized = resize_to_square(cropped, self._config.output_size)

            output_path = build_timestamped_path(self._config.output_dir)
            save_png(resized, output_path)
            print(f"Saved face crop from scene '{scene_name}' to {output_path}")
            return True
        except Exception as error:
            print(f"Capture pipeline failed: {error}")
            return False

    def _toggle_debug_mode(self) -> None:
        self._debug_enabled = not self._debug_enabled
        if self._debug_enabled:
            self._register_debug_hotkeys()
            self._mark_preview_refresh(capture_new_frame=True)
            print(
                "Debug mode enabled."
                f" {format_crop_settings(self._get_crop_settings())}"
            )
        else:
            self._unregister_debug_hotkeys()
            self._close_preview_window()
            print(
                "Debug mode disabled."
                f" {format_crop_settings(self._get_crop_settings())}"
            )

    def _register_debug_hotkeys(self) -> None:
        if self._debug_hotkeys:
            return

        bindings = {
            "num 1": "previous_face",
            "num 6": "left",
            "num 4": "right",
            "num 2": "up",
            "num 8": "down",
            "num 9": "pageup",
            "num 7": "next_face",
            "num 3": "pagedown",
        }
        for hotkey_name, action in bindings.items():
            handle = keyboard.add_hotkey(
                hotkey_name,
                lambda debug_action=action: self._handle_debug_action(debug_action),
                suppress=True,
            )
            self._debug_hotkeys.append(handle)

    def _handle_debug_action(self, action: str) -> None:
        if action == "previous_face":
            self._select_relative_face(-1)
            return
        if action == "next_face":
            self._select_relative_face(1)
            return
        self._adjust_crop(action)

    def _select_relative_face(self, step: int) -> None:
        with self._preview_lock:
            face_count = len(self._preview_face_boxes)
            if face_count == 0:
                print("No alternate anime face detected in current preview frame.")
                return
            self._selected_face_index = (self._selected_face_index + step) % face_count
            self._preview_face_box = self._preview_face_boxes[self._selected_face_index]
            self._preview_needs_redraw = True
            selected = self._selected_face_index + 1
        print(f"Selected character {selected}/{face_count}")

    def _unregister_debug_hotkeys(self) -> None:
        for handle in self._debug_hotkeys:
            keyboard.remove_hotkey(handle)
        self._debug_hotkeys.clear()

    def _adjust_crop(self, action: str) -> None:
        try:
            with self._config_lock:
                updated = apply_debug_adjustment(
                    self._current_crop_settings_unlocked(),
                    action,
                    shift_pressed=keyboard.is_pressed("shift"),
                    ctrl_pressed=keyboard.is_pressed("ctrl"),
                )
                self._config.crop_scale = updated.scale
                self._config.crop_offset_x = updated.offset_x
                self._config.crop_offset_y = updated.offset_y
                update_crop_config(self._config.config_data, updated)
                write_config_file(self._config.config_path, self._config.config_data)
        except Exception as error:
            print(f"Failed to update crop settings: {error}")
            return

        self._mark_preview_refresh(capture_new_frame=False)
        print(f"Updated crop settings: {format_crop_settings(updated)}")

    def _get_crop_settings(self) -> CropSettings:
        with self._config_lock:
            return self._current_crop_settings_unlocked()

    def _current_crop_settings_unlocked(self) -> CropSettings:
        return CropSettings(
            scale=self._config.crop_scale,
            offset_x=self._config.crop_offset_x,
            offset_y=self._config.crop_offset_y,
        )

    def _capture_program_frame(self) -> tuple[str, Any]:
        with self._capture_lock:
            return self._capture.capture_program_frame()

    def _capture_preview_frame(self) -> tuple[str, Any]:
        with self._capture_lock:
            return self._capture.capture_preview_frame()

    def _detect_largest_face(self, frame: Any) -> FaceBox | None:
        with self._detector_lock:
            face_boxes = self._detect_faces(frame, fast=False)
        return self._select_configured_face(face_boxes)

    def _detect_preview_face(self, frame: Any) -> FaceBox | None:
        with self._preview_detector_lock:
            face_boxes = self._detect_faces(frame, fast=True)
        with self._preview_lock:
            self._preview_face_boxes = face_boxes
            self._selected_face_index = clamp_face_index(
                self._selected_face_index,
                len(face_boxes),
            )
        return self._select_configured_face(face_boxes)

    def _detect_preview_faces(self, frame: Any) -> list[FaceBox]:
        with self._preview_detector_lock:
            return self._detect_faces(frame, fast=True)

    def _detect_faces(self, frame: Any, *, fast: bool) -> list[FaceBox]:
        detector = self._preview_detector if fast else self._detector
        if fast and hasattr(detector, "detect_faces_fast"):
            return detector.detect_faces_fast(frame)
        if hasattr(detector, "detect_faces"):
            return detector.detect_faces(frame)
        face_box = detector.detect_largest_face_fast(frame) if fast else detector.detect_largest_face(frame)
        return [] if face_box is None else [face_box]

    def _select_configured_face(self, face_boxes: list[FaceBox]) -> FaceBox | None:
        if not face_boxes:
            return None
        with self._preview_lock:
            selected_index = clamp_face_index(self._selected_face_index, len(face_boxes))
        return face_boxes[selected_index]

    def _tick_debug_preview(self) -> None:
        if not self._debug_enabled:
            return

        should_capture = False
        should_redraw = False
        with self._preview_lock:
            now = time.monotonic()
            should_capture = (
                now >= self._preview_next_refresh_at
                and not self._preview_refresh_in_progress
            )
            if should_capture:
                self._preview_refresh_in_progress = True
            should_redraw = self._preview_needs_redraw

        if should_capture:
            worker = threading.Thread(
                target=self._refresh_debug_preview_worker,
                daemon=True,
            )
            worker.start()

        if should_redraw:
            self._render_debug_preview()

        cv2.waitKey(1)

    def _refresh_debug_preview_worker(self) -> None:
        try:
            scene_name, frame = self._capture_preview_frame()
            with self._preview_lock:
                self._preview_frame = frame
                self._preview_scene_name = scene_name
                self._preview_face_box = None
                self._preview_face_boxes = []
                self._preview_status_message = "Detecting anime face..."
                self._preview_needs_redraw = True
            face_boxes = self._detect_preview_faces(frame)
            face_box = self._select_configured_face(face_boxes)
            status_message = None
            if face_box is None:
                status_message = "No anime face detected in current frame"
            with self._preview_lock:
                self._preview_frame = frame
                self._preview_scene_name = scene_name
                self._preview_face_boxes = face_boxes
                self._selected_face_index = clamp_face_index(
                    self._selected_face_index,
                    len(face_boxes),
                )
                self._preview_face_box = face_box
                self._preview_status_message = status_message
                self._preview_needs_redraw = True
                self._preview_next_refresh_at = (
                    time.monotonic() + DEBUG_PREVIEW_REFRESH_SECONDS
                )
        except Exception as error:
            with self._preview_lock:
                self._preview_frame = None
                self._preview_scene_name = ""
                self._preview_face_box = None
                self._preview_face_boxes = []
                self._preview_status_message = f"Preview capture failed: {error}"
                self._preview_needs_redraw = True
                self._preview_next_refresh_at = (
                    time.monotonic() + DEBUG_PREVIEW_REFRESH_SECONDS
                )
        finally:
            with self._preview_lock:
                self._preview_refresh_in_progress = False

    def _render_debug_preview(self) -> None:
        with self._preview_lock:
            frame = self._preview_frame
            scene_name = self._preview_scene_name
            face_box = self._preview_face_box
            face_boxes = list(self._preview_face_boxes)
            selected_face_index = self._selected_face_index
            status_message = self._preview_status_message
            self._preview_needs_redraw = False

        if frame is None:
            preview = build_preview_message_frame(
                status_message or "Waiting for preview frame"
            )
        else:
            preview = build_debug_preview_frame(
                frame,
                scene_name=scene_name,
                crop_settings=self._get_crop_settings(),
                output_size=self._config.output_size,
                face_box=face_box,
                face_boxes=face_boxes,
                selected_face_index=selected_face_index,
                status_message=status_message,
            )

        cv2.imshow(
            DEBUG_PREVIEW_WINDOW_NAME,
            fit_preview_frame(preview),
        )

    def _close_preview_window(self) -> None:
        with self._preview_lock:
            self._preview_frame = None
            self._preview_scene_name = ""
            self._preview_face_box = None
            self._preview_face_boxes = []
            self._selected_face_index = 0
            self._preview_status_message = None
            self._preview_needs_redraw = False
            self._preview_next_refresh_at = 0.0
            self._preview_refresh_in_progress = False
        try:
            cv2.destroyWindow(DEBUG_PREVIEW_WINDOW_NAME)
        except cv2.error:
            pass

    def _mark_preview_refresh(self, *, capture_new_frame: bool) -> None:
        with self._preview_lock:
            self._preview_needs_redraw = True
            if capture_new_frame or self._preview_frame is None:
                self._preview_next_refresh_at = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture anime face crops from the active OBS program scene."
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Capture a single frame immediately and exit.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.toml"),
        help="Path to config.toml. Defaults to ./config.toml if present.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_app_config(args.config)
    app = FaceCaptureApp(config)
    try:
        if args.once:
            return 0 if app.run_once() else 1
        app.run_hotkey_loop()
        return 0
    except KeyboardInterrupt:
        print("Exiting.")
        return 0
    finally:
        app.close()


def load_app_config(config_path: Path) -> AppConfig:
    resolved_path = config_path.expanduser()
    config_data = load_config_file(resolved_path)
    return AppConfig(
        config_path=resolved_path,
        config_data=config_data,
        hotkey=str(config_data["hotkey"]),
        obs=ObsConnectionConfig(
            host=str(config_data["obs"]["host"]),
            port=int(config_data["obs"]["port"]),
            password=str(config_data["obs"]["password"]),
            timeout_seconds=float(config_data["obs"].get("timeout_seconds", 3.0)),
        ),
        crop_scale=float(config_data["crop"]["scale"]),
        crop_offset_x=float(config_data["crop"].get("offset_x", 0.0)),
        crop_offset_y=float(config_data["crop"].get("offset_y", 0.0)),
        output_dir=Path(str(config_data["output"]["dir"])),
        output_size=int(config_data["output"]["size"]),
        failed_dir=Path(str(config_data["output"]["failed_dir"])),
        detector_backend=str(config_data["detector"].get("backend", "yolo")),
        model_path=Path(str(config_data["assets"].get("anime_face_model", ""))),
        cascade_path=Path(str(config_data["assets"]["anime_face_cascade"])),
        detector_confidence=float(config_data["detector"].get("confidence", 0.35)),
        detector_iou=float(config_data["detector"].get("iou", 0.5)),
        detector_image_size=int(config_data["detector"].get("image_size", 960)),
        detector_preview_image_size=int(
            config_data["detector"].get("preview_image_size", 640)
        ),
        detector_device=normalize_optional_string(
            config_data["detector"].get("device", "cuda:0")
        ),
        fallback_to_cascade=bool(config_data["detector"].get("fallback_to_cascade", True)),
    )


def build_detector(config: AppConfig, *, fast: bool) -> Any:
    backend = config.detector_backend.lower()
    if backend == "yolo":
        settings = YoloDetectorSettings(
            confidence=config.detector_confidence,
            iou=config.detector_iou,
            image_size=(
                config.detector_preview_image_size if fast else config.detector_image_size
            ),
            device=config.detector_device,
        )
        try:
            return YoloAnimeFaceDetector(config.model_path, settings)
        except Exception:
            if not config.fallback_to_cascade:
                raise
            print(
                "YOLO anime face model unavailable; falling back to "
                f"cascade detector at {config.cascade_path}."
            )

    if backend not in {"cascade", "yolo"}:
        raise ValueError(f"Unsupported detector backend: {config.detector_backend}")

    if not fast:
        return AnimeFaceDetector(config.cascade_path)

    return AnimeFaceDetector(
        config.cascade_path,
        DetectorSettings(
            scale_factor=1.07,
            min_neighbors=5,
            min_size=(24, 24),
            min_size_ratio=0.055,
            fallback_min_neighbors=5,
            fallback_min_size_ratio=0.055,
            upscale_factor=1.0,
            retry_angles=(),
            min_area_ratio=0.0015,
            lower_region_start_ratio=0.78,
            lower_region_min_area_ratio=0.01,
        ),
    )


def load_config_file(config_path: Path) -> dict[str, Any]:
    config_path = config_path.expanduser()
    if config_path.exists():
        with config_path.open("rb") as file:
            loaded = tomllib.load(file)
    elif config_path.name == "config.toml":
        loaded = {}
    else:
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return deep_merge(DEFAULT_CONFIG, loaded)


def deep_merge(defaults: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for key, default_value in defaults.items():
        override_value = overrides.get(key)
        if isinstance(default_value, dict):
            override_dict = override_value if isinstance(override_value, dict) else {}
            merged[key] = deep_merge(default_value, override_dict)
        elif override_value is None:
            merged[key] = default_value
        else:
            merged[key] = override_value

    for key, override_value in overrides.items():
        if key not in merged:
            merged[key] = override_value
    return merged


def normalize_optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "auto"}:
        return None
    return text


def clamp_face_index(index: int, face_count: int) -> int:
    if face_count <= 0:
        return 0
    return min(max(index, 0), face_count - 1)


if __name__ == "__main__":
    raise SystemExit(main())
