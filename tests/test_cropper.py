import numpy as np

from cropper import compute_square_crop, crop_square, resize_to_square


def test_compute_square_crop_centers_face_by_default() -> None:
    crop = compute_square_crop(
        (300, 400, 3),
        (100, 80, 50, 60),
        scale=2.2,
    )

    assert crop == (59, 44, 132)


def test_compute_square_crop_shifts_toward_edges_without_overflow() -> None:
    crop = compute_square_crop(
        (200, 200, 3),
        (150, 20, 80, 80),
        scale=2.2,
        offset_x=0.3,
        offset_y=0.0,
    )

    assert crop == (24, 0, 176)


def test_compute_square_crop_caps_side_to_image_short_edge() -> None:
    crop = compute_square_crop(
        (120, 300, 3),
        (80, 10, 120, 120),
        scale=2.2,
    )

    assert crop == (80, 0, 120)


def test_resize_pipeline_outputs_fixed_square_size() -> None:
    image = np.zeros((220, 220, 3), dtype=np.uint8)
    crop = compute_square_crop(
        image.shape,
        (60, 50, 40, 40),
        scale=2.2,
    )

    cropped = crop_square(image, crop)
    resized = resize_to_square(cropped, 180)

    assert resized.shape == (180, 180, 3)


def test_positive_offsets_move_face_right_and_down() -> None:
    centered = compute_square_crop(
        (300, 300, 3),
        (100, 100, 50, 50),
        scale=2.0,
        offset_x=0.0,
        offset_y=0.0,
    )
    shifted = compute_square_crop(
        (300, 300, 3),
        (100, 100, 50, 50),
        scale=2.0,
        offset_x=0.2,
        offset_y=0.1,
    )

    assert shifted[0] < centered[0]
    assert shifted[1] < centered[1]
