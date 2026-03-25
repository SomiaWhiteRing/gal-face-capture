from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from anime_face_detector import FaceBox


SquareCrop = tuple[int, int, int]


def compute_square_crop(
    image_shape: tuple[int, ...],
    face_box: FaceBox,
    *,
    scale: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> SquareCrop:
    image_height, image_width = image_shape[:2]
    face_x, face_y, face_width, face_height = face_box

    target_side = int(round(max(face_width, face_height) * scale))
    side = max(1, min(target_side, image_width, image_height))

    face_center_x = face_x + (face_width / 2.0)
    face_center_y = face_y + (face_height / 2.0)

    # Positive offsets move the face inside the final crop right/down.
    crop_center_x = face_center_x - (offset_x * side)
    crop_center_y = face_center_y - (offset_y * side)

    left = int(round(crop_center_x - (side / 2.0)))
    top = int(round(crop_center_y - (side / 2.0)))

    max_left = image_width - side
    max_top = image_height - side
    left = min(max(left, 0), max_left)
    top = min(max(top, 0), max_top)
    return (left, top, side)


def crop_square(image: np.ndarray, square_crop: SquareCrop) -> np.ndarray:
    left, top, side = square_crop
    return image[top : top + side, left : left + side].copy()


def resize_to_square(image: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def save_png(image: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(output_path), image)
    if not success:
        raise OSError(f"Failed to write image to {output_path}")


def build_timestamped_path(output_dir: Path, *, suffix: str = ".png") -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    candidate = output_dir / f"{timestamp}{suffix}"
    if not candidate.exists():
        return candidate

    counter = 1
    while True:
        candidate = output_dir / f"{timestamp}_{counter:03d}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1
