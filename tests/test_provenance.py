"""Tests for 3x3 homogeneous affine CoordinateProvenanceTree."""

from __future__ import annotations

import math
import random

import cv2
import numpy as np
import pytest

from vision_sleuth.core.provenance import CoordinateProvenanceTree
from vision_sleuth.core.types import BBox
from vision_sleuth.tools.image_ops import (
    crop_and_zoom,
    letterbox_pad_image,
    resize_image,
    rotate_image,
)


def _marker_centroid(img: np.ndarray, threshold: float = 120.0) -> tuple[float, float]:
    """Compute intensity-weighted centroid of a bright synthetic marker dot."""
    gray = img if img.ndim == 2 else img[:, :, 0]
    mask = gray.astype(np.float64)
    weights = np.where(mask >= threshold, mask, 0.0)
    total = float(weights.sum())
    assert total > 0.0, "Marker disappeared after transforms"
    ys, xs = np.indices(gray.shape, dtype=np.float64)
    cx = float((xs * weights).sum() / total)
    cy = float((ys * weights).sum() / total)
    return (cx, cy)


def _draw_gaussian_dot(img: np.ndarray, cx: float, cy: float, sigma: float = 3.0) -> None:
    h, w = img.shape[:2]
    ys, xs = np.indices((h, w), dtype=np.float64)
    blob = 255.0 * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma**2))
    blob_u8 = np.clip(np.round(blob), 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img[:] = np.maximum(img, blob_u8)
    else:
        for ch in range(img.shape[2]):
            img[:, :, ch] = np.maximum(img[:, :, ch], blob_u8)


def test_sixty_random_multilayer_roundtrips_algebraic_and_pixel() -> None:
    """Gate 1: >= 50 random 3-5 layer nested transforms with max_err <= 1.0 px."""
    rng = random.Random(20261226)
    max_alg_err = 0.0
    max_pixel_err = 0.0

    for trial in range(60):
        root_w = rng.randint(640, 1100)
        root_h = rng.randint(480, 900)
        tree = CoordinateProvenanceTree(root_w, root_h)
        cur_img = np.zeros((root_h, root_w, 3), dtype=np.uint8)
        cur_node = "root"

        # Place target marker comfortably inside the root image.
        target_x = rng.uniform(0.30 * root_w, 0.70 * root_w)
        target_y = rng.uniform(0.30 * root_h, 0.70 * root_h)
        _draw_gaussian_dot(cur_img, target_x, target_y, sigma=4.0)

        num_layers = rng.randint(3, 5)
        for layer in range(num_layers):
            node = tree.get_node(cur_node)
            mx, my = tree.project_point(target_x, target_y, "root", cur_node)

            # Force a mix of ops while keeping marker safely away from borders.
            candidates = ["crop", "resize", "rotate", "letterbox"]
            if node.width < 180 or node.height < 180:
                candidates.remove("crop")
            op = "crop" if layer == 0 else rng.choice(candidates)

            if op == "crop":
                margin = 28.0
                max_left = max(0, int(math.floor(mx - margin)))
                max_top = max(0, int(math.floor(my - margin)))
                min_right = min(node.width, int(math.ceil(mx + margin)))
                min_bottom = min(node.height, int(math.ceil(my + margin)))
                x0 = rng.randint(0, max_left)
                y0 = rng.randint(0, max_top)
                x1 = rng.randint(min_right, node.width)
                y1 = rng.randint(min_bottom, node.height)
                if x1 - x0 < 64 or y1 - y0 < 64:
                    # Fallback to mild resize if crop window would be too tight.
                    res = resize_image(
                        cur_img,
                        tree,
                        cur_node,
                        int(round(node.width * 1.15)),
                        int(round(node.height * 1.15)),
                    )
                else:
                    res = crop_and_zoom(cur_img, tree, cur_node, (x0, y0, x1, y1), max_side=1024)
            elif op == "resize":
                scale = rng.uniform(0.75, 1.45)
                nw = max(128, min(1024, int(round(node.width * scale))))
                nh = max(128, min(1024, int(round(node.height * scale))))
                res = resize_image(cur_img, tree, cur_node, nw, nh)
            elif op == "rotate":
                if rng.random() < 0.4:
                    angle = float(rng.choice([90, 180, 270, -90]))
                else:
                    angle = rng.uniform(-42.0, 42.0)
                res = rotate_image(cur_img, tree, cur_node, angle_deg=angle, expand=True)
            else:
                tw = rng.randint(max(180, int(node.width * 0.8)), max(260, int(node.width * 1.3)))
                th = rng.randint(max(180, int(node.height * 0.8)), max(260, int(node.height * 1.3)))
                res = letterbox_pad_image(cur_img, tree, cur_node, tw, th)

            cur_img = res.image
            cur_node = res.node_id

        # 1) Algebraic roundtrip root -> leaf -> root
        lx, ly = tree.project_point(target_x, target_y, "root", cur_node)
        rx, ry = tree.project_point(lx, ly, cur_node, "root")
        alg_err = math.hypot(rx - target_x, ry - target_y)
        max_alg_err = max(max_alg_err, alg_err)
        assert alg_err <= 1e-6, f"trial={trial} algebraic error={alg_err}"

        # 2) Pixel-level roundtrip via actual warped marker centroid
        det_lx, det_ly = _marker_centroid(cur_img, threshold=120.0)
        det_rx, det_ry = tree.project_point(det_lx, det_ly, cur_node, "root")
        pixel_err = math.hypot(det_rx - target_x, det_ry - target_y)
        max_pixel_err = max(max_pixel_err, pixel_err)
        assert pixel_err <= 1.0, (
            f"trial={trial} layers={num_layers} pixel_err={pixel_err:.4f} "
            f"target=({target_x:.2f},{target_y:.2f}) recovered=({det_rx:.2f},{det_ry:.2f})"
        )

    assert max_alg_err <= 1e-6
    assert max_pixel_err <= 1.0


def test_project_bbox_and_polygon_nested() -> None:
    tree = CoordinateProvenanceTree(1000, 800)
    r1 = tree.add_crop("root", 100, 50, 700, 550)  # 600x500
    r2 = tree.add_resize(r1.node_id, 300, 250)  # 0.5x
    r3 = tree.add_rotate(r2.node_id, 90.0, expand=True)  # 250x300

    root_box = BBox(x0=200.0, y0=150.0, x1=400.0, y1=350.0, label="target", score=0.95)
    leaf_poly = tree.project_bbox_as_polygon(root_box, "root", r3.node_id)
    back_box = tree.project_bbox(
        (
            float(leaf_poly[:, 0].min()),
            float(leaf_poly[:, 1].min()),
            float(leaf_poly[:, 0].max()),
            float(leaf_poly[:, 1].max()),
        ),
        r3.node_id,
        "root",
    )
    assert math.isclose(back_box.x0, root_box.x0, abs_tol=1e-6)
    assert math.isclose(back_box.y0, root_box.y0, abs_tol=1e-6)
    assert math.isclose(back_box.x1, root_box.x1, abs_tol=1e-6)
    assert math.isclose(back_box.y1, root_box.y1, abs_tol=1e-6)

    # Boundary clipping test
    overflow_box = BBox(x0=-20.0, y0=-10.0, x1=1200.0, y1=900.0)
    clipped = tree.project_bbox(overflow_box, "root", "root", clip=True)
    assert clipped.as_tuple() == (0.0, 0.0, 1000.0, 800.0)


def test_project_mask_back_to_root() -> None:
    root_h, root_w = 600, 800
    tree = CoordinateProvenanceTree(root_w, root_h)
    img = np.zeros((root_h, root_w), dtype=np.uint8)
    cx, cy, radius = 430, 290, 40
    cv2.circle(img, (cx, cy), radius, 255, thickness=-1)
    root_mask = (img > 127).astype(np.uint8)

    step1 = crop_and_zoom(img, tree, "root", (250, 120, 650, 480), max_side=1024)
    step2 = rotate_image(step1.image, tree, step1.node_id, angle_deg=23.5, expand=True)
    step3 = resize_image(step2.image, tree, step2.node_id, 520, 440)

    leaf_mask = (step3.image > 127).astype(np.uint8)
    recovered = tree.project_mask(leaf_mask, step3.node_id, "root", threshold=0.5)

    inter = int(np.logical_and(root_mask == 1, recovered == 1).sum())
    union = int(np.logical_or(root_mask == 1, recovered == 1).sum())
    iou = inter / union
    assert iou >= 0.96, f"Expected high mask IoU, got {iou:.4f}"

    rx, ry = _marker_centroid(recovered * 255, threshold=128.0)
    err = math.hypot(rx - cx, ry - cy)
    assert err <= 1.0, f"Mask centroid error too large: {err:.4f} px"


def test_tree_serialization_roundtrip() -> None:
    tree = CoordinateProvenanceTree(1920, 1080)
    n1 = tree.add_crop("root", 200, 100, 1200, 900)
    n2 = tree.add_rotate(n1.node_id, 37.0, expand=True)
    n3 = tree.add_letterbox_pad(n2.node_id, 640, 640)

    restored = CoordinateProvenanceTree.from_dict(tree.to_dict())
    assert restored.get_lineage(n3.node_id) == ["root", n1.node_id, n2.node_id, n3.node_id]

    p_orig = tree.project_point(321.5, 456.25, n3.node_id, "root")
    p_restored = restored.project_point(321.5, 456.25, n3.node_id, "root")
    assert math.hypot(p_orig[0] - p_restored[0], p_orig[1] - p_restored[1]) < 1e-12


def test_invalid_inputs_raise() -> None:
    tree = CoordinateProvenanceTree(200, 200)
    with pytest.raises(ValueError):
        tree.add_crop("root", 10, 10, 250, 100)
    with pytest.raises(KeyError):
        tree.get_node("missing")
    with pytest.raises(ValueError):
        tree.project_mask(np.zeros((10, 10), dtype=np.uint8), "root", "root")
