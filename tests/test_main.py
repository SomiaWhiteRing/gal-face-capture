import numpy as np
import threading

from main import (
    FaceCaptureApp,
    box_iou,
    build_face_crop,
    build_face_signature,
    centers_are_close,
    clamp_face_index,
    face_similarity,
    resolve_preview_render_interval,
    stabilize_face_boxes,
)
from runtime_config import CropSettings


def test_clamp_face_index_bounds_to_available_faces() -> None:
    assert clamp_face_index(-1, 3) == 0
    assert clamp_face_index(10, 3) == 2
    assert clamp_face_index(2, 0) == 0


def test_resolve_preview_render_interval_uses_fps() -> None:
    assert round(resolve_preview_render_interval(60), 4) == 0.0167
    assert round(resolve_preview_render_interval(0), 4) == 0.0167


def test_build_face_crop_uses_same_crop_pipeline_as_preview() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[40:160, 80:200] = (20, 160, 240)

    cropped, square_crop = build_face_crop(
        frame,
        (100, 60, 40, 40),
        CropSettings(scale=2.2, offset_x=0.0, offset_y=0.0),
        180,
    )

    assert square_crop == (76, 36, 88)
    assert cropped.shape == (180, 180, 3)


def test_debug_preview_crop_source_returns_current_selected_frame_copy() -> None:
    app = object.__new__(FaceCaptureApp)
    app._debug_enabled = True
    app._preview_lock = threading.Lock()
    app._preview_scene_name = "debug-scene"
    app._preview_face_box = (10, 20, 30, 40)
    app._preview_frame = np.zeros((80, 100, 3), dtype=np.uint8)

    source = app._get_debug_preview_crop_source()

    assert source is not None
    scene_name, frame, face_box = source
    frame[0, 0] = (255, 255, 255)
    assert scene_name == "debug-scene"
    assert face_box == (10, 20, 30, 40)
    assert np.array_equal(app._preview_frame[0, 0], np.zeros(3, dtype=np.uint8))


def test_box_iou_reports_overlap_ratio() -> None:
    assert round(box_iou((0, 0, 100, 100), (50, 50, 100, 100)), 3) == 0.143


def test_centers_are_close_accepts_same_character_jitter() -> None:
    assert centers_are_close(
        (100, 100, 80, 80),
        (130, 105, 78, 82),
        ratio_threshold=0.6,
    )


def test_stabilize_face_boxes_keeps_box_for_tiny_jitter() -> None:
    previous = [(100, 100, 80, 80)]
    detected = [(103, 98, 80, 80)]

    stabilized = stabilize_face_boxes(
        previous,
        detected,
        iou_threshold=0.25,
        center_ratio_threshold=0.6,
    )

    assert stabilized == previous


def test_stabilize_face_boxes_smooths_larger_same_character_move() -> None:
    stabilized = stabilize_face_boxes(
        [(100, 100, 80, 80)],
        [(130, 105, 80, 80)],
        iou_threshold=0.25,
        center_ratio_threshold=0.6,
    )

    assert stabilized == [(110, 102, 80, 80)]


def test_face_similarity_matches_same_patch_across_frames() -> None:
    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    frame[30:80, 30:80] = (20, 160, 240)
    signature = build_face_signature(frame, (30, 30, 50, 50))

    assert face_similarity(signature, frame, (31, 31, 50, 50)) > 0.95


def test_face_similarity_rejects_different_patch() -> None:
    first_frame = np.zeros((120, 120, 3), dtype=np.uint8)
    second_frame = np.zeros((120, 120, 3), dtype=np.uint8)
    first_frame[30:80, 30:80] = (20, 160, 240)
    second_frame[30:80, 30:80] = (240, 40, 40)
    signature = build_face_signature(first_frame, (30, 30, 50, 50))

    assert face_similarity(signature, second_frame, (30, 30, 50, 50)) < 0.5
