"""Unit tests for provenance-tracked image manipulation tools."""

from __future__ import annotations

import cv2
import numpy as np

from vision_sleuth.core.provenance import CoordinateProvenanceTree
from vision_sleuth.tools.image_ops import (
    _rect_overlap_area,
    crop_and_zoom,
    draw_coord_grid,
    enhance_contrast,
    foveated_overview,
    letterbox_pad_image,
    overlay_som,
    rotate_image,
)


def test_foveated_overview_and_crop_and_zoom() -> None:
    img = np.zeros((2160, 3840, 3), dtype=np.uint8)
    tree = CoordinateProvenanceTree(3840, 2160)

    ov = foveated_overview(img, tree, "root", max_side=768)
    assert max(ov.width, ov.height) == 768
    assert ov.image.shape == (ov.height, ov.width, 3)

    # Normalized small crop -> 1:1 native resolution (no downscale)
    small = crop_and_zoom(img, tree, "root", (0.1, 0.2, 0.2, 0.3), max_side=1024, normalized=True)
    assert small.width == 384
    assert small.height == 216

    # Large crop -> downscaled to max_side=512
    large = crop_and_zoom(img, tree, "root", (0, 0, 2000, 1000), max_side=512)
    assert max(large.width, large.height) == 512
    assert len(tree.get_lineage(large.node_id)) == 3  # root -> crop -> resize


def test_rotate_right_angles_match_cv2() -> None:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(120, 180, 3), dtype=np.uint8)

    for angle, cv_code in (
        (90.0, cv2.ROTATE_90_CLOCKWISE),
        (180.0, cv2.ROTATE_180),
        (270.0, cv2.ROTATE_90_COUNTERCLOCKWISE),
    ):
        tree = CoordinateProvenanceTree(180, 120)
        res = rotate_image(img, tree, "root", angle_deg=angle, expand=True)
        expected = cv2.rotate(img, cv_code)
        assert np.array_equal(res.image, expected)


def test_enhance_contrast_and_grid_preserve_shape() -> None:
    gray = np.linspace(40, 160, 200 * 300, dtype=np.uint8).reshape(200, 300)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    enh_gray = enhance_contrast(gray, method="clahe", sharpen_strength=0.4)
    enh_bgr = enhance_contrast(bgr, method="clahe", sharpen_strength=0.4)
    assert enh_gray.shape == gray.shape
    assert enh_bgr.shape == bgr.shape

    grid_img = draw_coord_grid(bgr, rows=4, cols=4, normalized_labels=True)
    assert grid_img.shape == bgr.shape
    assert not np.array_equal(grid_img, bgr)


def test_overlay_som_unique_ids_and_collision_avoidance() -> None:
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    # Dense adjacent/overlapping boxes
    boxes = [
        (50, 50, 110, 110),
        (55, 55, 115, 115),
        (60, 60, 120, 120),
        (110, 50, 170, 110),
        (170, 50, 230, 110),
    ]
    out, markers = overlay_som(img, boxes, labels=[f"obj_{i}" for i in range(len(boxes))])
    assert out.shape == img.shape
    assert [m["id"] for m in markers] == [1, 2, 3, 4, 5]

    rects = [tuple(m["tag_rect"]) for m in markers]
    for x0, y0, x1, y1 in rects:
        assert 0 <= x0 < x1 <= 400
        assert 0 <= y0 < y1 <= 400

    # Verify greedy avoidance eliminates complete tag stacking.
    pair_overlaps = [
        _rect_overlap_area(rects[i], rects[j])
        for i in range(len(rects))
        for j in range(i + 1, len(rects))
    ]
    assert sum(pair_overlaps) == 0, f"Expected zero tag overlap, got {pair_overlaps}"


def test_letterbox_pad_grayscale_with_tuple_pad_value() -> None:
    gray = np.full((3, 5), 128, dtype=np.uint8)
    tree = CoordinateProvenanceTree(5, 3)
    res = letterbox_pad_image(
        gray,
        tree,
        "root",
        target_width=10,
        target_height=10,
        pad_value=(0, 0, 0),
    )
    assert res.image.shape == (10, 10)
    assert res.image.dtype == np.uint8
    assert res.image[0, 0] == 0
