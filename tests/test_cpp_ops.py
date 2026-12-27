"""Numerical alignment & edge-case tests for Phase 7 C++20 / pybind11 ops."""

from __future__ import annotations

import numpy as np
import pytest

from vision_sleuth.ops import (
    HAS_CPP_OPS,
    mask_connected_components,
    nms,
    soft_nms,
    som_greedy_layout,
)
from vision_sleuth.tools.image_ops import overlay_som


def _random_boxes(rng: np.random.Generator, n: int, width: int = 1024, height: int = 768) -> np.ndarray:
    cx = rng.uniform(0.0, float(width), size=n)
    cy = rng.uniform(0.0, float(height), size=n)
    bw = rng.uniform(8.0, 140.0, size=n)
    bh = rng.uniform(8.0, 140.0, size=n)
    x0 = np.clip(cx - bw * 0.5, 0.0, float(width - 1))
    y0 = np.clip(cy - bh * 0.5, 0.0, float(height - 1))
    x1 = np.clip(cx + bw * 0.5, x0 + 1.0, float(width))
    y1 = np.clip(cy + bh * 0.5, y0 + 1.0, float(height))
    return np.stack([x0, y0, x1, y1], axis=1).astype(np.float64)


def test_python_reference_edge_cases() -> None:
    empty_b = np.empty((0, 4), dtype=np.float64)
    empty_s = np.empty((0,), dtype=np.float64)
    assert nms(empty_b, empty_s, backend="python").shape == (0,)

    idx, sc = soft_nms(empty_b, empty_s, backend="python")
    assert idx.shape == (0,) and sc.shape == (0,)

    cc = mask_connected_components(np.zeros((16, 16), dtype=np.uint8), backend="python")
    assert cc["components"] == []
    assert int(cc["filtered_mask"].sum()) == 0

    rects = som_greedy_layout(
        np.empty((0, 4), dtype=np.float64),
        np.empty((0, 2), dtype=np.int32),
        640,
        480,
        backend="python",
    )
    assert rects.shape == (0, 4)


@pytest.mark.skipif(not HAS_CPP_OPS, reason="C++20 _cpp_ops extension not built in this environment")
def test_nms_cpp_matches_python_exact() -> None:
    rng = np.random.default_rng(2026)

    # Empty & single
    empty_b = np.empty((0, 4), dtype=np.float64)
    empty_s = np.empty((0,), dtype=np.float64)
    assert np.array_equal(nms(empty_b, empty_s, backend="cpp"), nms(empty_b, empty_s, backend="python"))

    single_b = np.array([[10.0, 20.0, 50.0, 60.0]], dtype=np.float64)
    single_s = np.array([0.9], dtype=np.float64)
    assert np.array_equal(nms(single_b, single_s, backend="cpp"), nms(single_b, single_s, backend="python"))

    # Zero-area & identical-score ties
    tie_b = np.array(
        [
            [0.0, 0.0, 100.0, 100.0],
            [5.0, 5.0, 105.0, 105.0],
            [10.0, 10.0, 10.0, 10.0],  # zero area
            [200.0, 200.0, 300.0, 300.0],
            [200.0, 200.0, 300.0, 300.0],
        ],
        dtype=np.float64,
    )
    tie_s = np.array([0.5, 0.5, 0.8, 0.5, 0.5], dtype=np.float64)
    for thr in (0.1, 0.5, 0.8):
        assert np.array_equal(
            nms(tie_b, tie_s, thr, backend="cpp"),
            nms(tie_b, tie_s, thr, backend="python"),
        )

    # Dense N=1000 random overlapping boxes
    boxes = _random_boxes(rng, 1000, width=512, height=512)
    scores = rng.uniform(0.05, 1.0, size=1000)
    for thr in (0.3, 0.5, 0.7):
        got = nms(boxes, scores, thr, backend="cpp")
        ref = nms(boxes, scores, thr, backend="python")
        assert np.array_equal(got, ref)


@pytest.mark.skipif(not HAS_CPP_OPS, reason="C++20 _cpp_ops extension not built in this environment")
@pytest.mark.parametrize("method", ["gaussian", "linear"])
def test_soft_nms_cpp_matches_python_exact(method: str) -> None:
    rng = np.random.default_rng(77 if method == "gaussian" else 99)
    boxes = _random_boxes(rng, 500, width=480, height=360)
    scores = rng.uniform(0.05, 1.0, size=500)

    got_idx, got_scores = soft_nms(
        boxes, scores, sigma=0.5, iou_threshold=0.3, score_threshold=0.01, method=method, backend="cpp"
    )
    ref_idx, ref_scores = soft_nms(
        boxes, scores, sigma=0.5, iou_threshold=0.3, score_threshold=0.01, method=method, backend="python"
    )
    assert np.array_equal(got_idx, ref_idx)
    max_diff = float(np.max(np.abs(got_scores - ref_scores))) if len(got_scores) else 0.0
    assert max_diff <= 1e-12


@pytest.mark.skipif(not HAS_CPP_OPS, reason="C++20 _cpp_ops extension not built in this environment")
@pytest.mark.parametrize("shape", [(512, 512), (1024, 1024)])
@pytest.mark.parametrize("connectivity", [4, 8])
def test_mask_connected_components_cpp_matches_python_exact(
    shape: tuple[int, int],
    connectivity: int,
) -> None:
    h, w = shape
    rng = np.random.default_rng(1234 + h + connectivity)
    mask = np.zeros((h, w), dtype=np.uint8)

    # Edge-touching rectangle with an interior hole
    mask[0:90, 0:110] = 1
    mask[25:55, 30:70] = 0

    # Bottom-right edge-touching block
    mask[h - 80 : h, w - 120 : w] = 1

    # Diagonal 1-px bridge (differs under 4 vs 8 connectivity)
    mask[180:220, 180:220] = 1
    mask[220:260, 220:260] = 1

    # Multiple overlapping blobs
    yy, xx = np.ogrid[:h, :w]
    for _ in range(10):
        cx = int(rng.integers(40, w - 40))
        cy = int(rng.integers(40, h - 40))
        r = int(rng.integers(14, 42))
        mask[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = 1

    # Sub-threshold noise specks
    for _ in range(40):
        ny = int(rng.integers(0, h - 2))
        nx = int(rng.integers(0, w - 2))
        mask[ny : ny + 2, nx : nx + 2] = 1

    got = mask_connected_components(mask, min_area=64, connectivity=connectivity, backend="cpp")
    ref = mask_connected_components(mask, min_area=64, connectivity=connectivity, backend="python")

    assert np.array_equal(got["filtered_mask"], ref["filtered_mask"])
    assert len(got["components"]) == len(ref["components"])
    for g, r in zip(got["components"], ref["components"], strict=True):
        assert g["area"] == r["area"]
        assert g["bbox"] == r["bbox"]
        assert g["perimeter"] == r["perimeter"]
        assert abs(g["centroid"][0] - r["centroid"][0]) <= 1e-12
        assert abs(g["centroid"][1] - r["centroid"][1]) <= 1e-12


@pytest.mark.skipif(not HAS_CPP_OPS, reason="C++20 _cpp_ops extension not built in this environment")
def test_som_greedy_layout_cpp_matches_python_exact() -> None:
    rng = np.random.default_rng(31415)
    n = 300
    # Heavily clustered boxes to force collision avoidance & staggered shifts
    cx = rng.normal(320.0, 55.0, size=n)
    cy = rng.normal(240.0, 45.0, size=n)
    bw = rng.uniform(20.0, 80.0, size=n)
    bh = rng.uniform(20.0, 80.0, size=n)
    boxes = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1)
    tag_sizes = np.stack(
        [rng.integers(18, 36, size=n), rng.integers(16, 26, size=n)],
        axis=1,
    ).astype(np.int32)

    got = som_greedy_layout(boxes, tag_sizes, 640, 480, backend="cpp")
    ref = som_greedy_layout(boxes, tag_sizes, 640, 480, backend="python")
    assert np.array_equal(got, ref)


@pytest.mark.skipif(not HAS_CPP_OPS, reason="C++20 _cpp_ops extension not built in this environment")
def test_overlay_som_end_to_end_uses_cpp_identically() -> None:
    rng = np.random.default_rng(42)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    boxes = _random_boxes(rng, 40, width=640, height=480).tolist()
    canvas_cpp, markers_cpp = overlay_som(img, boxes, labels=[f"obj_{i}" for i in range(40)])

    # Compare tag_rect against direct Python reference via same computed tag sizes
    tag_sizes = np.asarray(
        [[m["tag_rect"][2] - m["tag_rect"][0], m["tag_rect"][3] - m["tag_rect"][1]] for m in markers_cpp],
        dtype=np.int32,
    )
    ref_rects = som_greedy_layout(np.asarray(boxes, dtype=np.float64), tag_sizes, 640, 480, backend="python")
    got_rects = np.asarray([m["tag_rect"] for m in markers_cpp], dtype=np.int32)
    assert np.array_equal(got_rects, ref_rects)
    assert canvas_cpp.shape == img.shape


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_and_negative_tag_sizes_rejected(bad_val: float) -> None:
    backends = ["python", "cpp"] if HAS_CPP_OPS else ["python"]
    good_boxes = np.array([[10.0, 20.0, 50.0, 60.0], [15.0, 25.0, 55.0, 65.0]], dtype=np.float64)
    good_scores = np.array([0.9, 0.8], dtype=np.float64)
    bad_boxes = good_boxes.copy()
    bad_boxes[0, 2] = bad_val
    bad_scores = good_scores.copy()
    bad_scores[1] = bad_val
    good_tags = np.array([[20, 18], [20, 18]], dtype=np.int32)
    bad_tags = np.array([[-1, 18], [20, 18]], dtype=np.int32)

    for backend in backends:
        with pytest.raises(ValueError):
            nms(bad_boxes, good_scores, backend=backend)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            nms(good_boxes, bad_scores, backend=backend)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            soft_nms(bad_boxes, good_scores, backend=backend)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            soft_nms(good_boxes, bad_scores, backend=backend)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            som_greedy_layout(bad_boxes, good_tags, 200, 200, backend=backend)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            som_greedy_layout(good_boxes, bad_tags, 200, 200, backend=backend)  # type: ignore[arg-type]


@pytest.mark.skipif(not HAS_CPP_OPS, reason="C++20 _cpp_ops extension not built in this environment")
def test_som_greedy_layout_extreme_finite_coords_match_python() -> None:
    boxes = np.array(
        [
            [1e30, 1e30, 1e30, 1e30],
            [-1e30, -1e30, -1e30, -1e30],
            [-500.0, 200.0, 1e18, 1e20],
        ],
        dtype=np.float64,
    )
    tag_sizes = np.array([[20, 18], [20, 18], [24, 20]], dtype=np.int32)
    got = som_greedy_layout(boxes, tag_sizes, 640, 480, backend="cpp")
    ref = som_greedy_layout(boxes, tag_sizes, 640, 480, backend="python")
    assert np.array_equal(got, ref)
    assert tuple(got[0]) == (620, 462, 640, 480)
