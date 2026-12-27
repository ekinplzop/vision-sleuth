"""Pure Python/NumPy reference implementations matching C++20 `_cpp_ops` 100%."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _box_iou_scalar(a: np.ndarray, area_a: float, b: np.ndarray, area_b: float) -> float:
    ix0 = max(float(a[0]), float(b[0]))
    iy0 = max(float(a[1]), float(b[1]))
    ix1 = min(float(a[2]), float(b[2]))
    iy1 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    uni = area_a + area_b - inter
    return (inter / uni) if uni > 0.0 else 0.0


def nms_py(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.5,
) -> np.ndarray:
    """Greedy NMS matching C++20 `nms_impl` (stable descending sort by score)."""
    b = np.ascontiguousarray(boxes, dtype=np.float64)
    s = np.ascontiguousarray(scores, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4).")
    if s.ndim != 1 or s.shape[0] != b.shape[0]:
        raise ValueError("scores must have shape (N,) matching boxes.")
    if not math.isfinite(iou_threshold):
        raise ValueError("iou_threshold must be finite.")
    n = int(b.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.int64)
    if not np.all(np.isfinite(b)):
        raise ValueError("boxes must contain only finite values.")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must contain only finite values.")

    order = sorted(range(n), key=lambda idx: -float(s[idx]))
    areas = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    suppressed = [False] * n
    keep: list[int] = []

    for p in range(n):
        i = order[p]
        if suppressed[i]:
            continue
        keep.append(i)
        bi = b[i]
        area_i = float(areas[i])
        for q in range(p + 1, n):
            j = order[q]
            if suppressed[j]:
                continue
            if _box_iou_scalar(bi, area_i, b[j], float(areas[j])) > iou_threshold:
                suppressed[j] = True

    return np.asarray(keep, dtype=np.int64)


def soft_nms_py(
    boxes: np.ndarray,
    scores: np.ndarray,
    sigma: float = 0.5,
    iou_threshold: float = 0.3,
    score_threshold: float = 0.001,
    method: str = "gaussian",
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative Soft-NMS matching C++20 `soft_nms_impl`."""
    b = np.ascontiguousarray(boxes, dtype=np.float64)
    s = np.ascontiguousarray(scores, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4).")
    if s.ndim != 1 or s.shape[0] != b.shape[0]:
        raise ValueError("scores must have shape (N,) matching boxes.")
    if method not in {"gaussian", "linear"}:
        raise ValueError("soft_nms method must be 'gaussian' or 'linear'.")
    if not (math.isfinite(sigma) and math.isfinite(iou_threshold) and math.isfinite(score_threshold)):
        raise ValueError("sigma, iou_threshold, and score_threshold must be finite.")
    if method == "gaussian" and sigma <= 0.0:
        raise ValueError("soft_nms sigma must be > 0 for gaussian method.")

    n = int(b.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float64)
    if not np.all(np.isfinite(b)):
        raise ValueError("boxes must contain only finite values.")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must contain only finite values.")

    work_scores = [float(v) for v in s]
    areas = [float(max(0.0, b[i, 2] - b[i, 0]) * max(0.0, b[i, 3] - b[i, 1])) for i in range(n)]
    active = [True] * n
    keep_idx: list[int] = []
    keep_scores: list[float] = []

    for _ in range(n):
        best_idx = -1
        best_score = -math.inf
        for i in range(n):
            if active[i] and work_scores[i] > best_score:
                best_score = work_scores[i]
                best_idx = i
        if best_idx < 0 or best_score < score_threshold:
            break

        active[best_idx] = False
        keep_idx.append(best_idx)
        keep_scores.append(best_score)

        bi = b[best_idx]
        area_i = areas[best_idx]
        for j in range(n):
            if not active[j]:
                continue
            iou = _box_iou_scalar(bi, area_i, b[j], areas[j])
            if method == "gaussian":
                work_scores[j] *= math.exp(-(iou * iou) / sigma)
            elif iou > iou_threshold:
                work_scores[j] *= 1.0 - iou
            if work_scores[j] < score_threshold:
                active[j] = False

    return np.asarray(keep_idx, dtype=np.int64), np.asarray(keep_scores, dtype=np.float64)


def mask_connected_components_py(
    mask: np.ndarray,
    min_area: int = 1,
    connectivity: int = 8,
) -> dict[str, Any]:
    """Connected-component filtering & geometry stats matching C++20 implementation."""
    import cv2

    if connectivity not in {4, 8}:
        raise ValueError("connectivity must be 4 or 8.")
    if min_area < 0:
        raise ValueError("min_area must be >= 0.")

    arr = np.ascontiguousarray(mask, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError("mask must be a 2D uint8 array (H, W).")

    binary = (arr != 0).astype(np.uint8)
    h, w = binary.shape
    filtered = np.zeros((h, w), dtype=np.uint8)
    if h == 0 or w == 0 or not np.any(binary):
        return {"filtered_mask": filtered, "components": []}

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=connectivity
    )

    # Vectorized exposed 4-neighbor boundary edge count per pixel.
    padded = np.pad(binary, pad_width=1, mode="constant", constant_values=0)
    exposed = (
        (padded[:-2, 1:-1] == 0).astype(np.int64)
        + (padded[2:, 1:-1] == 0).astype(np.int64)
        + (padded[1:-1, :-2] == 0).astype(np.int64)
        + (padded[1:-1, 2:] == 0).astype(np.int64)
    )
    perimeters = np.bincount(
        labels.ravel(),
        weights=(exposed * binary).ravel(),
        minlength=num_labels,
    )

    keep_flags = np.zeros((num_labels,), dtype=bool)
    components: list[dict[str, Any]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        keep_flags[lbl] = True
        x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        components.append(
            {
                "area": area,
                "centroid": [float(centroids[lbl, 0]), float(centroids[lbl, 1])],
                "bbox": [x0, y0, x0 + bw, y0 + bh],
                "perimeter": int(round(float(perimeters[lbl]))),
            }
        )

    components.sort(key=lambda c: (-c["area"], c["bbox"][1], c["bbox"][0]))
    filtered[keep_flags[labels]] = 1
    return {"filtered_mask": filtered, "components": components}


def _rect_overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0
    return (ix1 - ix0) * (iy1 - iy0)


def som_greedy_layout_py(
    boxes: np.ndarray,
    tag_sizes: np.ndarray,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    """Greedy SoM tag collision-avoidance layout matching C++20 `som_greedy_layout_impl`."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image_width and image_height must be positive.")

    b = np.ascontiguousarray(boxes, dtype=np.float64)
    ts = np.ascontiguousarray(tag_sizes, dtype=np.int32)
    if b.ndim != 2 or b.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4).")
    if ts.ndim != 2 or ts.shape[1] != 2 or ts.shape[0] != b.shape[0]:
        raise ValueError("tag_sizes must have shape (N, 2) matching boxes.")

    n = int(b.shape[0])
    out = np.zeros((n, 4), dtype=np.int32)
    if n > 0:
        if not np.all(np.isfinite(b)):
            raise ValueError("boxes must contain only finite values.")
        if np.any(ts < 0):
            raise ValueError("tag_sizes must be non-negative.")
    placed_tags: list[tuple[int, int, int, int]] = []

    for idx in range(n):
        bw = int(ts[idx, 0])
        bh = int(ts[idx, 1])
        x0 = max(0, min(image_width - 1, int(round(float(b[idx, 0])))))
        y0 = max(0, min(image_height - 1, int(round(float(b[idx, 1])))))
        x1 = max(x0 + 1, min(image_width, int(round(float(b[idx, 2])))))
        y1 = max(y0 + 1, min(image_height, int(round(float(b[idx, 3])))))

        candidates = [
            (x0, y0 - bh),
            (x0, y0),
            (x1 - bw, y0 - bh),
            (x0, y1),
            (x1 - bw, y1),
            (x1 - bw, y0),
            (x0, y1 - bh),
            (x1 - bw, y1 - bh),
            (max(0, (x0 + x1 - bw) // 2), max(0, (y0 + y1 - bh) // 2)),
        ]
        for step in range(1, 5):
            candidates.append((x0 + step * (bw + 2), max(0, y0 - bh)))
            candidates.append((x0, y0 + step * (bh + 2)))
            candidates.append((x0, max(0, y0 - (step + 1) * (bh + 2))))

        best_rect: tuple[int, int, int, int] = (0, 0, bw, bh)
        best_cost = float("inf")
        for cand_x, cand_y in candidates:
            cx0 = max(0, min(image_width - bw, cand_x))
            cy0 = max(0, min(image_height - bh, cand_y))
            rect = (cx0, cy0, cx0 + bw, cy0 + bh)
            overlap = sum(_rect_overlap_area(rect, prev) for prev in placed_tags)
            dist = abs(cx0 - x0) + abs(cy0 - y0)
            cost = overlap * 100.0 + dist * 0.05
            if cost < best_cost:
                best_cost = cost
                best_rect = rect
                if overlap == 0 and dist <= bh + 2:
                    break

        placed_tags.append(best_rect)
        out[idx] = best_rect

    return out
