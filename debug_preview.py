from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from anime_face_detector import FaceBox
from cropper import compute_square_crop, crop_square, resize_to_square
from runtime_config import CropSettings, format_crop_settings


DEBUG_PREVIEW_WINDOW_NAME = "Game Face Capture Debug"
PREVIEW_MAX_WIDTH = 1600
PREVIEW_MAX_HEIGHT = 900
PREVIEW_THUMBNAIL_SIZE = 180


def build_debug_preview_frame(
    frame: np.ndarray,
    *,
    scene_name: str,
    crop_settings: CropSettings,
    output_size: int,
    face_box: FaceBox | None,
    face_boxes: Sequence[FaceBox] | None = None,
    selected_face_index: int = 0,
    status_message: str | None = None,
) -> np.ndarray:
    preview = frame.copy()
    boxes = list(face_boxes or ([] if face_box is None else [face_box]))

    for index, candidate_box in enumerate(boxes):
        face_x, face_y, face_width, face_height = candidate_box
        color = (0, 215, 255) if index == selected_face_index else (180, 180, 180)
        thickness = 3 if index == selected_face_index else 2
        cv2.rectangle(
            preview,
            (face_x, face_y),
            (face_x + face_width, face_y + face_height),
            color,
            thickness,
        )
        cv2.putText(
            preview,
            str(index + 1),
            (face_x, max(18, face_y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    if face_box is not None:
        crop_left, crop_top, crop_side = compute_square_crop(
            frame.shape,
            face_box,
            scale=crop_settings.scale,
            offset_x=crop_settings.offset_x,
            offset_y=crop_settings.offset_y,
        )
        cv2.rectangle(
            preview,
            (crop_left, crop_top),
            (crop_left + crop_side, crop_top + crop_side),
            (80, 255, 80),
            4,
        )

        crop_preview = resize_to_square(
            crop_square(frame, (crop_left, crop_top, crop_side)),
            output_size,
        )
        preview = overlay_crop_thumbnail(preview, crop_preview)
    else:
        status_message = status_message or "No anime face detected in current frame"

    lines = [
        f"Scene: {scene_name}",
        f"Crop: {format_crop_settings(crop_settings)}",
        "Yellow = detected face, Green = final crop",
    ]
    if boxes:
        lines.append(f"Character: {selected_face_index + 1}/{len(boxes)} (Numpad1/7)")
    if status_message:
        lines.append(status_message)

    return add_hud(preview, lines)


def build_preview_message_frame(
    message: str,
    *,
    width: int = 1280,
    height: int = 720,
) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (26, 26, 26)
    return add_hud(frame, [message])


def overlay_crop_thumbnail(frame: np.ndarray, crop_preview: np.ndarray) -> np.ndarray:
    thumbnail = resize_to_square(crop_preview, PREVIEW_THUMBNAIL_SIZE)
    output = frame.copy()
    margin = 24
    top = margin
    left = max(margin, output.shape[1] - PREVIEW_THUMBNAIL_SIZE - margin)
    bottom = top + PREVIEW_THUMBNAIL_SIZE
    right = left + PREVIEW_THUMBNAIL_SIZE

    cv2.rectangle(
        output,
        (left - 4, top - 28),
        (right + 4, bottom + 4),
        (0, 0, 0),
        thickness=-1,
    )
    cv2.putText(
        output,
        "180x180",
        (left, top - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    output[top:bottom, left:right] = thumbnail
    cv2.rectangle(
        output,
        (left - 2, top - 2),
        (right + 2, bottom + 2),
        (255, 255, 255),
        2,
    )
    return output


def add_hud(frame: np.ndarray, lines: Sequence[str]) -> np.ndarray:
    overlay = frame.copy()
    panel_padding = 18
    line_height = 30
    panel_width = min(max(420, int(frame.shape[1] * 0.42)), frame.shape[1] - 32)
    panel_height = (len(lines) * line_height) + (panel_padding * 2)

    top_left = (16, 16)
    bottom_right = (16 + panel_width, 16 + panel_height)
    cv2.rectangle(overlay, top_left, bottom_right, (0, 0, 0), thickness=-1)

    alpha = 0.58
    blended = cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0.0)

    for index, line in enumerate(lines):
        y = top_left[1] + panel_padding + 22 + (index * line_height)
        cv2.putText(
            blended,
            line,
            (top_left[0] + panel_padding, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return blended


def fit_preview_frame(
    frame: np.ndarray,
    *,
    max_width: int = PREVIEW_MAX_WIDTH,
    max_height: int = PREVIEW_MAX_HEIGHT,
) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale == 1.0:
        return frame

    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    return cv2.resize(
        frame,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )
