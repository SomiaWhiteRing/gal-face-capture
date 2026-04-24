import numpy as np

from debug_preview import build_debug_preview_frame, fit_preview_frame
from runtime_config import CropSettings


def test_build_debug_preview_frame_draws_overlay_boxes() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    preview = build_debug_preview_frame(
        frame,
        scene_name="test-scene",
        crop_settings=CropSettings(scale=2.2, offset_x=0.0, offset_y=0.0),
        output_size=180,
        face_box=(100, 60, 40, 40),
    )

    assert preview.shape == frame.shape
    assert np.any(preview != frame)


def test_build_debug_preview_frame_handles_missing_face() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    preview = build_debug_preview_frame(
        frame,
        scene_name="test-scene",
        crop_settings=CropSettings(scale=2.2, offset_x=0.0, offset_y=0.0),
        output_size=180,
        face_box=None,
        status_message="No anime face detected in current frame",
    )

    assert preview.shape == frame.shape
    assert np.any(preview != frame)


def test_build_debug_preview_frame_draws_multiple_face_boxes() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    preview = build_debug_preview_frame(
        frame,
        scene_name="test-scene",
        crop_settings=CropSettings(scale=2.2, offset_x=0.0, offset_y=0.0),
        output_size=180,
        face_box=(180, 60, 40, 40),
        face_boxes=[(40, 60, 40, 40), (180, 60, 40, 40)],
        selected_face_index=1,
    )

    assert preview.shape == frame.shape
    assert np.any(preview != frame)


def test_fit_preview_frame_downscales_large_images() -> None:
    frame = np.zeros((1200, 2000, 3), dtype=np.uint8)
    fitted = fit_preview_frame(frame, max_width=1000, max_height=700)

    assert fitted.shape[1] <= 1000
    assert fitted.shape[0] <= 700
