from anime_face_detector import (
    filter_face_candidates,
    resolve_region,
    select_largest_face,
    sort_faces_for_selection,
)


def test_select_largest_face_returns_biggest_box() -> None:
    boxes = [
        (10, 10, 20, 20),
        (5, 5, 15, 40),
        (0, 0, 30, 25),
    ]

    assert select_largest_face(boxes) == (0, 0, 30, 25)


def test_select_largest_face_handles_empty_input() -> None:
    assert select_largest_face([]) is None


def test_sort_faces_for_selection_orders_left_to_right() -> None:
    boxes = [
        (200, 10, 40, 40),
        (20, 10, 80, 80),
        (120, 10, 30, 30),
    ]

    assert sort_faces_for_selection(boxes) == [
        (20, 10, 80, 80),
        (120, 10, 30, 30),
        (200, 10, 40, 40),
    ]


def test_filter_face_candidates_rejects_small_lower_ui_false_positive() -> None:
    boxes = [
        (470, 900, 58, 58),
        (939, 219, 297, 297),
    ]

    filtered = filter_face_candidates(
        boxes,
        (1206, 2144),
        min_area_ratio=0.0015,
        lower_region_start_ratio=0.78,
        lower_region_min_area_ratio=0.01,
    )

    assert filtered == [(939, 219, 297, 297)]


def test_filter_face_candidates_keeps_large_face_even_in_lower_region() -> None:
    boxes = [(400, 700, 220, 220)]

    filtered = filter_face_candidates(
        boxes,
        (1080, 1920),
        min_area_ratio=0.0015,
        lower_region_start_ratio=0.78,
        lower_region_min_area_ratio=0.01,
    )

    assert filtered == boxes


def test_resolve_region_translates_ratio_to_pixels() -> None:
    assert resolve_region((1206, 2144), (0.2, 0.0, 0.6, 0.72)) == (429, 0, 1286, 868)


def test_resolve_region_clamps_to_image_bounds() -> None:
    assert resolve_region((100, 200), (0.8, 0.9, 0.5, 0.4)) == (160, 90, 40, 10)
