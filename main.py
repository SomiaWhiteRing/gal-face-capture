from __future__ import annotations

import argparse
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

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
from logging_config import setup_logging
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
    "logging": {
        "path": "logs/game-face-capture.log",
        "level": "INFO",
        "console": True,
        "max_bytes": 1_000_000,
        "backup_count": 3,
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
        "stabilize_iou": 0.25,
        "stabilize_center_ratio": 0.6,
        "stabilize_similarity": 0.72,
        "stabilize_missing_frames": 4,
        "preview_render_fps": 60,
        "preview_detection_interval": 0.0,
        "fallback_to_cascade": True,
    },
}


LOGGER = logging.getLogger(__name__)


DEFAULT_PREVIEW_RENDER_FPS = 60.0
NUMPAD_DEBUG_ACTIONS = {
    79: "previous_face",
    75: "right",
    77: "left",
    80: "up",
    72: "down",
    73: "pageup",
    71: "next_face",
    81: "pagedown",
}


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
    log_path: Path
    log_level: str
    log_console: bool
    log_max_bytes: int
    log_backup_count: int
    detector_backend: str
    model_path: Path
    cascade_path: Path
    detector_confidence: float
    detector_iou: float
    detector_image_size: int
    detector_preview_image_size: int
    detector_device: str | None
    stabilize_iou: float
    stabilize_center_ratio: float
    stabilize_similarity: float
    stabilize_missing_frames: int
    preview_render_fps: float
    preview_detection_interval: float
    fallback_to_cascade: bool


@dataclass(slots=True)
class StableFace:
    box: FaceBox
    signature: Any


class FaceCaptureApp:
    def __init__(self, config: AppConfig) -> None:
        self._config = config
        LOGGER.info(
            "Initializing app detector=%s model=%s cascade=%s device=%s image_size=%s preview_image_size=%s",
            config.detector_backend,
            config.model_path,
            config.cascade_path,
            config.detector_device,
            config.detector_image_size,
            config.detector_preview_image_size,
        )
        self._busy = threading.Lock()
        self._config_lock = threading.Lock()
        self._capture_lock = threading.Lock()
        self._detector_lock = threading.Lock()
        self._preview_detector_lock = threading.Lock()
        self._capture = ObsProgramCapture(config.obs)
        self._detector = build_detector(config, fast=False)
        self._preview_detector = build_detector(config, fast=True)
        self._debug_enabled = False
        self._debug_hotkeys: list[Callable[[], None]] = []
        self._preview_lock = threading.Lock()
        self._preview_frame = None
        self._preview_scene_name = ""
        self._preview_face_box: FaceBox | None = None
        self._preview_face_boxes: list[FaceBox] = []
        self._selected_face_index = 0
        self._stable_preview_faces: list[FaceBox] = []
        self._stable_preview_tracks: list[StableFace] = []
        self._stable_preview_misses = 0
        self._preview_status_message: str | None = None
        self._preview_needs_redraw = False
        self._preview_last_render_at = 0.0
        self._preview_next_refresh_at = 0.0
        self._preview_refresh_in_progress = False
        self._toggle_debug_requested = False

    def close(self) -> None:
        LOGGER.debug("Closing app resources")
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
        LOGGER.info("Starting hotkey loop hotkey=%s", self._config.hotkey)
        print(f"Listening for hotkey: {self._config.hotkey}")
        print("Press Numpad0 to toggle debug mode.")
        print("Press Ctrl+C to exit.")
        keyboard.add_hotkey(self._config.hotkey, self._handle_hotkey)
        keyboard.on_press_key("num 0", self._request_toggle_debug_mode, suppress=False)
        try:
            while True:
                self._process_pending_debug_toggle()
                self._tick_debug_preview()
                time.sleep(0.03)
        finally:
            keyboard.clear_all_hotkeys()
            self._debug_hotkeys.clear()
            self._debug_enabled = False
            self._close_preview_window()

    def _request_toggle_debug_mode(self, event: keyboard.KeyboardEvent) -> None:
        if not bool(getattr(event, "is_keypad", False)):
            return
        self._toggle_debug_requested = True

    def _process_pending_debug_toggle(self) -> None:
        if not self._toggle_debug_requested:
            return
        self._toggle_debug_requested = False
        self._toggle_debug_mode()

    def _handle_hotkey(self) -> None:
        if not self._busy.acquire(blocking=False):
            LOGGER.info("Capture ignored because previous capture is still running")
            print("Capture already in progress, ignoring hotkey.")
            return
        LOGGER.info("Capture hotkey accepted")
        worker = threading.Thread(target=self._capture_worker, daemon=True)
        worker.start()

    def _capture_worker(self) -> None:
        try:
            self._capture_and_save()
        finally:
            self._busy.release()

    def _capture_and_save(self) -> bool:
        started_at = time.perf_counter()
        try:
            LOGGER.info("Capture pipeline started")
            debug_source = self._get_debug_preview_crop_source()
            if debug_source is None:
                scene_name, frame = self._capture_program_frame()
                LOGGER.debug(
                    "Captured program frame scene=%s shape=%s",
                    scene_name,
                    getattr(frame, "shape", None),
                )
                face_box = self._detect_largest_face(frame)
            else:
                scene_name, frame, face_box = debug_source
                LOGGER.debug(
                    "Using debug preview crop source scene=%s shape=%s face_box=%s",
                    scene_name,
                    getattr(frame, "shape", None),
                    face_box,
                )
            if face_box is None:
                failed_path = build_timestamped_path(self._config.failed_dir)
                save_png(frame, failed_path)
                print(
                    "No anime face detected."
                    f" Saved raw frame from scene '{scene_name}' to {failed_path}"
                )
                LOGGER.warning(
                    "No face detected scene=%s failed_path=%s elapsed_ms=%.1f",
                    scene_name,
                    failed_path,
                    elapsed_ms(started_at),
                )
                return False

            crop_settings = self._get_crop_settings()
            resized, square_crop = build_face_crop(
                frame,
                face_box,
                crop_settings,
                self._config.output_size,
            )

            output_path = build_timestamped_path(self._config.output_dir)
            save_png(resized, output_path)
            print(f"Saved face crop from scene '{scene_name}' to {output_path}")
            LOGGER.info(
                "Saved face crop scene=%s face_box=%s crop=%s output=%s elapsed_ms=%.1f",
                scene_name,
                face_box,
                square_crop,
                output_path,
                elapsed_ms(started_at),
            )
            return True
        except Exception as error:
            LOGGER.exception("Capture pipeline failed elapsed_ms=%.1f", elapsed_ms(started_at))
            print(f"Capture pipeline failed: {error}")
            return False

    def _get_debug_preview_crop_source(self) -> tuple[str, Any, FaceBox] | None:
        with self._preview_lock:
            if (
                not self._debug_enabled
                or self._preview_frame is None
                or self._preview_face_box is None
            ):
                return None
            return (
                self._preview_scene_name,
                self._preview_frame.copy(),
                self._preview_face_box,
            )

    def _toggle_debug_mode(self) -> None:
        self._debug_enabled = not self._debug_enabled
        if self._debug_enabled:
            LOGGER.info("Debug mode enabling")
            self._register_debug_hotkeys()
            self._mark_preview_refresh(capture_new_frame=True)
            print(
                "Debug mode enabled."
                f" {format_crop_settings(self._get_crop_settings())}"
            )
        else:
            LOGGER.info("Debug mode disabling")
            self._unregister_debug_hotkeys()
            self._close_preview_window()
            print(
                "Debug mode disabled."
                f" {format_crop_settings(self._get_crop_settings())}"
            )

    def _register_debug_hotkeys(self) -> None:
        if self._debug_hotkeys:
            return

        handle = keyboard.hook(self._handle_debug_key_event, suppress=False)
        self._debug_hotkeys.append(handle)

    def _handle_debug_key_event(self, event: keyboard.KeyboardEvent) -> None:
        if event.event_type != keyboard.KEY_DOWN:
            return
        if not bool(getattr(event, "is_keypad", False)):
            return
        action = NUMPAD_DEBUG_ACTIONS.get(int(event.scan_code))
        if action is None:
            return
        LOGGER.debug("Debug numpad action scan_code=%s action=%s", event.scan_code, action)
        self._handle_debug_action(action)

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
                LOGGER.info("Character switch ignored because no faces are available")
                print("No alternate anime face detected in current preview frame.")
                return
            self._selected_face_index = (self._selected_face_index + step) % face_count
            self._preview_face_box = self._preview_face_boxes[self._selected_face_index]
            self._preview_needs_redraw = True
            selected = self._selected_face_index + 1
        print(f"Selected character {selected}/{face_count}")
        LOGGER.info("Selected character selected=%s total=%s", selected, face_count)

    def _unregister_debug_hotkeys(self) -> None:
        for handle in self._debug_hotkeys:
            keyboard.unhook(handle)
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
            LOGGER.exception("Failed to update crop settings action=%s", action)
            print(f"Failed to update crop settings: {error}")
            return

        self._mark_preview_refresh(capture_new_frame=False)
        print(f"Updated crop settings: {format_crop_settings(updated)}")
        LOGGER.info("Updated crop settings action=%s settings=%s", action, updated)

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
        started_at = time.perf_counter()
        with self._detector_lock:
            face_boxes = self._detect_faces(frame, fast=False)
        selected = self._select_configured_face(face_boxes)
        LOGGER.info(
            "Program detection completed count=%s selected=%s elapsed_ms=%.1f",
            len(face_boxes),
            selected,
            elapsed_ms(started_at),
        )
        return selected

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
        started_at = time.perf_counter()
        with self._preview_detector_lock:
            face_boxes = self._detect_faces(frame, fast=True)
        LOGGER.debug(
            "Preview detection completed count=%s boxes=%s elapsed_ms=%.1f",
            len(face_boxes),
            face_boxes,
            elapsed_ms(started_at),
        )
        return face_boxes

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

    def _stabilize_preview_faces(
        self,
        frame: Any,
        detected_faces: list[FaceBox],
    ) -> list[FaceBox]:
        with self._preview_lock:
            previous_faces = [track.box for track in self._stable_preview_tracks]
            stable_tracks = stabilize_face_tracks(
                self._stable_preview_tracks,
                frame,
                detected_faces,
                iou_threshold=self._config.stabilize_iou,
                center_ratio_threshold=self._config.stabilize_center_ratio,
                similarity_threshold=self._config.stabilize_similarity,
            )
            if detected_faces:
                self._stable_preview_misses = 0
            else:
                self._stable_preview_misses += 1
                if self._stable_preview_misses <= self._config.stabilize_missing_frames:
                    stable_tracks = self._stable_preview_tracks

            if self._stable_preview_misses > self._config.stabilize_missing_frames:
                stable_tracks = []

            self._stable_preview_tracks = stable_tracks
            stable_faces = [track.box for track in stable_tracks]
            self._stable_preview_faces = stable_faces
            LOGGER.debug(
                "Preview stabilization previous=%s detected=%s stable=%s misses=%s",
                previous_faces,
                detected_faces,
                stable_faces,
                self._stable_preview_misses,
            )
            return list(stable_faces)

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
            render_interval = resolve_preview_render_interval(self._config.preview_render_fps)
            should_redraw = (
                self._preview_frame is not None
                and now - self._preview_last_render_at >= render_interval
            ) or self._preview_needs_redraw
            if should_redraw:
                self._preview_last_render_at = now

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
        started_at = time.perf_counter()
        try:
            scene_name, frame = self._capture_preview_frame()
            LOGGER.debug("Captured preview frame scene=%s shape=%s", scene_name, getattr(frame, "shape", None))
            with self._preview_lock:
                self._preview_frame = frame
                self._preview_scene_name = scene_name
                if self._preview_face_box is None:
                    self._preview_status_message = "Detecting anime face..."
                self._preview_needs_redraw = True
            detected_face_boxes = self._detect_preview_faces(frame)
            face_boxes = self._stabilize_preview_faces(frame, detected_face_boxes)
            face_box = self._select_configured_face(face_boxes)
            status_message = None
            if face_box is None:
                status_message = "No anime face detected in current frame"
            with self._preview_lock:
                if not self._debug_enabled:
                    LOGGER.debug("Preview refresh result ignored because debug mode is disabled")
                    return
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
                    time.monotonic() + self._config.preview_detection_interval
                )
            LOGGER.debug(
                "Preview refresh completed scene=%s detected=%s stable=%s selected=%s elapsed_ms=%.1f",
                scene_name,
                detected_face_boxes,
                face_boxes,
                face_box,
                elapsed_ms(started_at),
            )
        except Exception as error:
            LOGGER.exception("Preview refresh failed elapsed_ms=%.1f", elapsed_ms(started_at))
            with self._preview_lock:
                self._preview_frame = None
                self._preview_scene_name = ""
                self._preview_face_box = None
                self._preview_face_boxes = []
                self._preview_status_message = f"Preview capture failed: {error}"
                self._preview_needs_redraw = True
                self._preview_next_refresh_at = (
                    time.monotonic() + self._config.preview_detection_interval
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
            self._stable_preview_faces = []
            self._stable_preview_tracks = []
            self._stable_preview_misses = 0
            self._preview_status_message = None
            self._preview_needs_redraw = False
            self._preview_last_render_at = 0.0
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
    setup_logging(
        log_path=config.log_path,
        level_name=config.log_level,
        console=config.log_console,
        max_bytes=config.log_max_bytes,
        backup_count=config.log_backup_count,
    )
    LOGGER.info("Application starting config=%s once=%s", config.config_path, args.once)
    app = FaceCaptureApp(config)
    try:
        if args.once:
            return 0 if app.run_once() else 1
        app.run_hotkey_loop()
        return 0
    except KeyboardInterrupt:
        LOGGER.info("Interrupted by user")
        print("Exiting.")
        return 0
    finally:
        LOGGER.info("Application shutting down")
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
        log_path=Path(str(config_data["logging"].get("path", "logs/game-face-capture.log"))),
        log_level=str(config_data["logging"].get("level", "INFO")),
        log_console=bool(config_data["logging"].get("console", True)),
        log_max_bytes=int(config_data["logging"].get("max_bytes", 1_000_000)),
        log_backup_count=int(config_data["logging"].get("backup_count", 3)),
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
        stabilize_iou=float(config_data["detector"].get("stabilize_iou", 0.25)),
        stabilize_center_ratio=float(
            config_data["detector"].get("stabilize_center_ratio", 0.6)
        ),
        stabilize_similarity=float(
            config_data["detector"].get("stabilize_similarity", 0.72)
        ),
        stabilize_missing_frames=int(
            config_data["detector"].get("stabilize_missing_frames", 4)
        ),
        preview_render_fps=float(config_data["detector"].get("preview_render_fps", 60)),
        preview_detection_interval=float(
            config_data["detector"].get("preview_detection_interval", 0.0)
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


def elapsed_ms(started_at: float) -> float:
    return (time.perf_counter() - started_at) * 1000.0


def resolve_preview_render_interval(fps: float) -> float:
    if fps <= 0:
        fps = DEFAULT_PREVIEW_RENDER_FPS
    return 1.0 / fps


def build_face_crop(
    frame: Any,
    face_box: FaceBox,
    crop_settings: CropSettings,
    output_size: int,
) -> tuple[Any, tuple[int, int, int]]:
    square_crop = compute_square_crop(
        frame.shape,
        face_box,
        scale=crop_settings.scale,
        offset_x=crop_settings.offset_x,
        offset_y=crop_settings.offset_y,
    )
    cropped = crop_square(frame, square_crop)
    return resize_to_square(cropped, output_size), square_crop


def stabilize_face_boxes(
    previous_boxes: list[FaceBox],
    detected_boxes: list[FaceBox],
    *,
    iou_threshold: float,
    center_ratio_threshold: float,
) -> list[FaceBox]:
    tracks = [StableFace(box, None) for box in previous_boxes]
    return [
        track.box
        for track in stabilize_face_tracks(
            tracks,
            None,
            detected_boxes,
            iou_threshold=iou_threshold,
            center_ratio_threshold=center_ratio_threshold,
            similarity_threshold=1.0,
        )
    ]


def stabilize_face_tracks(
    previous_tracks: list[StableFace],
    frame: Any,
    detected_boxes: list[FaceBox],
    *,
    iou_threshold: float,
    center_ratio_threshold: float,
    similarity_threshold: float,
) -> list[StableFace]:
    if not previous_tracks:
        return [create_stable_face(frame, box) for box in detected_boxes]
    if not detected_boxes:
        return []

    remaining = list(detected_boxes)
    stabilized: list[StableFace] = []
    for previous_track in previous_tracks:
        match = pop_best_matching_box(
            previous_track,
            frame,
            remaining,
            iou_threshold=iou_threshold,
            center_ratio_threshold=center_ratio_threshold,
            similarity_threshold=similarity_threshold,
        )
        if match is None:
            stabilized.append(previous_track)
            continue
        signature = build_face_signature(frame, match)
        stabilized.append(
            StableFace(
                smooth_face_box(previous_track.box, match),
                signature if signature is not None else previous_track.signature,
            )
        )

    stabilized.extend(create_stable_face(frame, box) for box in remaining)
    return stabilized


def pop_best_matching_box(
    target_track: StableFace,
    frame: Any,
    candidates: list[FaceBox],
    *,
    iou_threshold: float,
    center_ratio_threshold: float,
    similarity_threshold: float,
) -> FaceBox | None:
    best_index = -1
    best_score = -1.0
    for index, candidate in enumerate(candidates):
        iou_score = box_iou(target_track.box, candidate)
        center_match = centers_are_close(
            target_track.box,
            candidate,
            ratio_threshold=center_ratio_threshold,
        )
        similarity_score = face_similarity(target_track.signature, frame, candidate)
        similarity_match = similarity_score >= similarity_threshold
        if iou_score < iou_threshold and not center_match and not similarity_match:
            continue
        score = max(iou_score, similarity_score * 0.95)
        LOGGER.debug(
            "Stabilization candidate target=%s candidate=%s iou=%.3f center_match=%s similarity=%.3f accepted=%s score=%.3f",
            target_track.box,
            candidate,
            iou_score,
            center_match,
            similarity_score,
            True,
            score,
        )
        if score > best_score:
            best_index = index
            best_score = score

    if best_index < 0:
        return None
    return candidates.pop(best_index)


def create_stable_face(frame: Any, box: FaceBox) -> StableFace:
    return StableFace(box, build_face_signature(frame, box))


def build_face_signature(frame: Any, box: FaceBox) -> Any:
    if frame is None:
        return None
    patch = extract_face_patch(frame, box)
    if patch is None:
        return None
    resized = cv2.resize(patch, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def extract_face_patch(frame: Any, box: FaceBox) -> Any:
    x, y, width, height = box
    image_height, image_width = frame.shape[:2]
    padding = int(round(max(width, height) * 0.2))
    left = max(0, x - padding)
    top = max(0, y - padding)
    right = min(image_width, x + width + padding)
    bottom = min(image_height, y + height + padding)
    if right <= left or bottom <= top:
        return None
    return frame[top:bottom, left:right]


def face_similarity(previous_signature: Any, frame: Any, box: FaceBox) -> float:
    if previous_signature is None or frame is None:
        return 0.0
    current_signature = build_face_signature(frame, box)
    if current_signature is None:
        return 0.0
    correlation = cv2.compareHist(previous_signature, current_signature, cv2.HISTCMP_CORREL)
    return max(0.0, min(1.0, float(correlation)))


def smooth_face_box(previous_box: FaceBox, current_box: FaceBox) -> FaceBox:
    if box_iou(previous_box, current_box) >= 0.75:
        return previous_box
    alpha = 0.35
    return tuple(
        int(round((previous_value * (1.0 - alpha)) + (current_value * alpha)))
        for previous_value, current_value in zip(previous_box, current_box)
    )


def box_iou(first_box: FaceBox, second_box: FaceBox) -> float:
    first_left, first_top, first_width, first_height = first_box
    second_left, second_top, second_width, second_height = second_box
    first_right = first_left + first_width
    first_bottom = first_top + first_height
    second_right = second_left + second_width
    second_bottom = second_top + second_height

    intersection_left = max(first_left, second_left)
    intersection_top = max(first_top, second_top)
    intersection_right = min(first_right, second_right)
    intersection_bottom = min(first_bottom, second_bottom)
    intersection_width = max(0, intersection_right - intersection_left)
    intersection_height = max(0, intersection_bottom - intersection_top)
    intersection_area = intersection_width * intersection_height
    if intersection_area == 0:
        return 0.0

    first_area = first_width * first_height
    second_area = second_width * second_height
    return intersection_area / float(first_area + second_area - intersection_area)


def centers_are_close(
    first_box: FaceBox,
    second_box: FaceBox,
    *,
    ratio_threshold: float,
) -> bool:
    first_x, first_y, first_width, first_height = first_box
    second_x, second_y, second_width, second_height = second_box
    first_center_x = first_x + (first_width / 2.0)
    first_center_y = first_y + (first_height / 2.0)
    second_center_x = second_x + (second_width / 2.0)
    second_center_y = second_y + (second_height / 2.0)
    max_allowed_distance = min(
        max(first_width, first_height),
        max(second_width, second_height),
    ) * ratio_threshold
    distance = ((first_center_x - second_center_x) ** 2 + (first_center_y - second_center_y) ** 2) ** 0.5
    return distance <= max_allowed_distance


if __name__ == "__main__":
    raise SystemExit(main())
