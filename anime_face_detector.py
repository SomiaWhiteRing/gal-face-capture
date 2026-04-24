from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


FaceBox = tuple[int, int, int, int]
RegionRatio = tuple[float, float, float, float]
LOGGER = logging.getLogger(__name__)


def select_largest_face(boxes: list[FaceBox]) -> FaceBox | None:
    if not boxes:
        return None
    return max(boxes, key=lambda box: box[2] * box[3])


def sort_faces_for_selection(boxes: list[FaceBox]) -> list[FaceBox]:
    return sorted(boxes, key=lambda box: (box[0] + (box[2] / 2.0), -box[2] * box[3]))


def filter_face_candidates(
    boxes: list[FaceBox],
    image_shape: tuple[int, ...],
    *,
    min_area_ratio: float,
    lower_region_start_ratio: float,
    lower_region_min_area_ratio: float,
) -> list[FaceBox]:
    image_height, image_width = image_shape[:2]
    image_area = image_height * image_width
    min_area = image_area * min_area_ratio
    lower_region_top = image_height * lower_region_start_ratio
    lower_region_min_area = image_area * lower_region_min_area_ratio

    filtered: list[FaceBox] = []
    for box in boxes:
        _, y, width, height = box
        area = width * height
        bottom = y + height
        if area < min_area:
            continue
        if bottom >= lower_region_top and area < lower_region_min_area:
            continue
        filtered.append(box)
    return filtered


def resolve_region(
    image_shape: tuple[int, ...],
    region_ratio: RegionRatio,
) -> tuple[int, int, int, int]:
    image_height, image_width = image_shape[:2]
    x_ratio, y_ratio, width_ratio, height_ratio = region_ratio
    left = max(0, int(round(image_width * x_ratio)))
    top = max(0, int(round(image_height * y_ratio)))
    width = max(1, int(round(image_width * width_ratio)))
    height = max(1, int(round(image_height * height_ratio)))
    width = min(width, image_width - left)
    height = min(height, image_height - top)
    return (left, top, width, height)


@dataclass(slots=True)
class DetectorSettings:
    scale_factor: float = 1.05
    min_neighbors: int = 5
    min_size: tuple[int, int] = (24, 24)
    min_size_ratio: float = 0.055
    fallback_min_neighbors: int = 3
    fallback_min_size_ratio: float = 0.035
    upscale_factor: float = 1.25
    retry_angles: tuple[float, ...] = (-12.0, 12.0)
    min_area_ratio: float = 0.0015
    lower_region_start_ratio: float = 0.78
    lower_region_min_area_ratio: float = 0.01
    roi_search_regions: tuple[RegionRatio, ...] = (
        (0.2, 0.0, 0.6, 0.72),
        (0.0, 0.0, 1.0, 0.65),
        (0.25, 0.0, 0.5, 0.7),
    )
    roi_scale_factor: float = 1.03
    roi_min_neighbors: int = 5
    roi_min_size_ratio: float = 0.055


@dataclass(slots=True)
class YoloDetectorSettings:
    confidence: float = 0.35
    iou: float = 0.5
    image_size: int = 960
    device: str | None = "cuda:0"
    max_detections: int = 8
    min_area_ratio: float = 0.0015
    lower_region_start_ratio: float = 0.78
    lower_region_min_area_ratio: float = 0.01


class YoloAnimeFaceDetector:
    def __init__(
        self,
        model_path: Path,
        settings: YoloDetectorSettings | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        if not self._model_path.exists():
            raise FileNotFoundError(
                f"YOLO anime face model not found: {self._model_path}. "
                "Run scripts/download_anime_face_model.py first."
            )
        self._settings = settings or YoloDetectorSettings()
        self._model = self._load_model(self._model_path)
        self._warmed_up = False
        LOGGER.info(
            "Loaded YOLO anime face detector model=%s device=%s image_size=%s confidence=%.3f iou=%.3f",
            self._model_path,
            self._settings.device,
            self._settings.image_size,
            self._settings.confidence,
            self._settings.iou,
        )

    def detect_largest_face(self, image: np.ndarray) -> FaceBox | None:
        return select_largest_face(self.detect_faces(image))

    def detect_largest_face_fast(self, image: np.ndarray) -> FaceBox | None:
        return select_largest_face(self.detect_faces(image))

    def detect_faces(self, image: np.ndarray) -> list[FaceBox]:
        boxes = self._predict_boxes(image)
        filtered = filter_face_candidates(
            boxes,
            image.shape,
            min_area_ratio=self._settings.min_area_ratio,
            lower_region_start_ratio=self._settings.lower_region_start_ratio,
            lower_region_min_area_ratio=self._settings.lower_region_min_area_ratio,
        )
        return sort_faces_for_selection(filtered)

    def _predict_boxes(self, image: np.ndarray) -> list[FaceBox]:
        if not self._warmed_up:
            self._warm_up(image)
            self._warmed_up = True

        results = self._model.predict(
            image,
            conf=self._settings.confidence,
            iou=self._settings.iou,
            imgsz=self._settings.image_size,
            device=self._settings.device,
            max_det=self._settings.max_detections,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        result_boxes = getattr(result, "boxes", None)
        if result_boxes is None or result_boxes.xyxy is None:
            return []

        image_height, image_width = image.shape[:2]
        boxes: list[FaceBox] = []
        for xyxy in result_boxes.xyxy.cpu().numpy():
            left, top, right, bottom = xyxy[:4]
            x = max(0, min(image_width - 1, int(round(left))))
            y = max(0, min(image_height - 1, int(round(top))))
            width = max(1, min(image_width - x, int(round(right - left))))
            height = max(1, min(image_height - y, int(round(bottom - top))))
            boxes.append((x, y, width, height))
        LOGGER.debug("YOLO predicted boxes=%s", boxes)
        return boxes

    @staticmethod
    def _load_model(model_path: Path) -> Any:
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "YOLO anime face detection requires the 'ultralytics' package. "
                "Install dependencies with: pip install -r requirements.txt"
            ) from error

        return YOLO(str(model_path))

    def _warm_up(self, image: np.ndarray) -> None:
        warmup_image = np.zeros_like(image[:64, :64])
        self._model.predict(
            warmup_image,
            conf=self._settings.confidence,
            iou=self._settings.iou,
            imgsz=self._settings.image_size,
            device=self._settings.device,
            max_det=1,
            verbose=False,
        )


class AnimeFaceDetector:
    def __init__(
        self,
        cascade_path: Path,
        settings: DetectorSettings | None = None,
    ) -> None:
        self._cascade_path = Path(cascade_path)
        self._settings = settings or DetectorSettings()
        self._cascade = cv2.CascadeClassifier(str(self._cascade_path))
        if self._cascade.empty():
            raise FileNotFoundError(
                f"Failed to load anime face cascade from {self._cascade_path}"
            )
        LOGGER.info("Loaded cascade anime face detector path=%s", self._cascade_path)

    def detect_largest_face(self, image: np.ndarray) -> FaceBox | None:
        return select_largest_face(self.detect_faces(image))

    def detect_faces(self, image: np.ndarray) -> list[FaceBox]:
        gray = self._prepare_gray(image)

        attempts = (
            self._detect_roi(gray),
            self._detect(gray),
            self._detect(
                gray,
                min_neighbors=self._settings.fallback_min_neighbors,
                min_size_ratio=self._settings.fallback_min_size_ratio,
            ),
            self._detect_upscaled(
                gray,
                self._settings.upscale_factor,
                min_neighbors=self._settings.fallback_min_neighbors,
                min_size_ratio=self._settings.fallback_min_size_ratio,
            ),
            self._detect_rotated(
                gray,
                self._settings.retry_angles,
                min_neighbors=self._settings.fallback_min_neighbors,
                min_size_ratio=self._settings.fallback_min_size_ratio,
            ),
        )
        for boxes in attempts:
            filtered = filter_face_candidates(
                boxes,
                gray.shape,
                min_area_ratio=self._settings.min_area_ratio,
                lower_region_start_ratio=self._settings.lower_region_start_ratio,
                lower_region_min_area_ratio=self._settings.lower_region_min_area_ratio,
            )
            if filtered:
                return sort_faces_for_selection(filtered)
        return []

    def detect_largest_face_fast(self, image: np.ndarray) -> FaceBox | None:
        return select_largest_face(self.detect_faces_fast(image))

    def detect_faces_fast(self, image: np.ndarray) -> list[FaceBox]:
        gray = self._prepare_gray(image)
        attempts = (
            self._detect_roi(gray),
            self._detect(gray),
        )
        for boxes in attempts:
            filtered = filter_face_candidates(
                boxes,
                gray.shape,
                min_area_ratio=self._settings.min_area_ratio,
                lower_region_start_ratio=self._settings.lower_region_start_ratio,
                lower_region_min_area_ratio=self._settings.lower_region_min_area_ratio,
            )
            if filtered:
                return sort_faces_for_selection(filtered)
        return []

    def _prepare_gray(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.equalizeHist(gray)

    def _detect(
        self,
        gray: np.ndarray,
        *,
        scale_factor: float | None = None,
        min_neighbors: int | None = None,
        min_size_ratio: float | None = None,
    ) -> list[FaceBox]:
        boxes = self._cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor or self._settings.scale_factor,
            minNeighbors=min_neighbors or self._settings.min_neighbors,
            minSize=self._resolve_min_size(
                gray.shape,
                min_size_ratio or self._settings.min_size_ratio,
            ),
        )
        return [tuple(int(value) for value in box) for box in boxes]

    def _detect_roi(self, gray: np.ndarray) -> list[FaceBox]:
        image_height, image_width = gray.shape[:2]
        candidates: list[FaceBox] = []
        for region_ratio in self._settings.roi_search_regions:
            left, top, width, height = resolve_region(
                (image_height, image_width),
                region_ratio,
            )
            roi = gray[top : top + height, left : left + width]
            boxes = self._detect(
                roi,
                scale_factor=self._settings.roi_scale_factor,
                min_neighbors=self._settings.roi_min_neighbors,
                min_size_ratio=self._settings.roi_min_size_ratio,
            )
            for x, y, box_width, box_height in boxes:
                candidates.append((x + left, y + top, box_width, box_height))
        return candidates

    def _detect_upscaled(
        self,
        gray: np.ndarray,
        scale: float,
        *,
        min_neighbors: int,
        min_size_ratio: float,
    ) -> list[FaceBox]:
        upscaled = cv2.resize(
            gray,
            dsize=None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_LINEAR,
        )
        boxes = self._detect(
            upscaled,
            min_neighbors=min_neighbors,
            min_size_ratio=min_size_ratio,
        )
        scaled_back: list[FaceBox] = []
        for x, y, width, height in boxes:
            scaled_back.append(
                (
                    int(round(x / scale)),
                    int(round(y / scale)),
                    int(round(width / scale)),
                    int(round(height / scale)),
                )
            )
        return scaled_back

    def _detect_rotated(
        self,
        gray: np.ndarray,
        angles: tuple[float, ...],
        *,
        min_neighbors: int,
        min_size_ratio: float,
    ) -> list[FaceBox]:
        mapped_boxes: list[FaceBox] = []
        image_height, image_width = gray.shape[:2]
        for angle in angles:
            rotated, inverse_matrix = rotate_image(gray, angle)
            for box in self._detect(
                rotated,
                min_neighbors=min_neighbors,
                min_size_ratio=min_size_ratio,
            ):
                mapped_boxes.append(
                    remap_box_to_original(
                        box,
                        inverse_matrix,
                        image_width=image_width,
                        image_height=image_height,
                    )
                )
        return mapped_boxes

    def _resolve_min_size(
        self,
        image_shape: tuple[int, ...],
        min_size_ratio: float,
    ) -> tuple[int, int]:
        image_height, image_width = image_shape[:2]
        dynamic_size = max(
            int(round(min(image_width, image_height) * min_size_ratio)),
            self._settings.min_size[0],
            self._settings.min_size[1],
        )
        return (dynamic_size, dynamic_size)


def rotate_image(image: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    bound_width = int(round((height * sin) + (width * cos)))
    bound_height = int(round((height * cos) + (width * sin)))

    matrix[0, 2] += (bound_width / 2.0) - center[0]
    matrix[1, 2] += (bound_height / 2.0) - center[1]

    rotated = cv2.warpAffine(
        image,
        matrix,
        (bound_width, bound_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, cv2.invertAffineTransform(matrix)


def remap_box_to_original(
    box: FaceBox,
    inverse_matrix: np.ndarray,
    *,
    image_width: int,
    image_height: int,
) -> FaceBox:
    x, y, width, height = box
    corners = np.array(
        [
            [x, y],
            [x + width, y],
            [x, y + height],
            [x + width, y + height],
        ],
        dtype=np.float32,
    )
    transformed = cv2.transform(np.array([corners]), inverse_matrix)[0]

    min_x = max(0, int(np.floor(transformed[:, 0].min())))
    min_y = max(0, int(np.floor(transformed[:, 1].min())))
    max_x = min(image_width, int(np.ceil(transformed[:, 0].max())))
    max_y = min(image_height, int(np.ceil(transformed[:, 1].max())))

    return (min_x, min_y, max_x - min_x, max_y - min_y)
