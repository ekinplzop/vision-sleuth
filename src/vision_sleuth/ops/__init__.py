"""Unified dispatch for geometry & SoM annotation ops (C++20 fast path + Python reference)."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from vision_sleuth.ops.reference import (
    mask_connected_components_py,
    nms_py,
    soft_nms_py,
    som_greedy_layout_py,
)

Backend = Literal["auto", "cpp", "python"]

try:
    from vision_sleuth.ops import _cpp_ops as _cpp_ext  # type: ignore[import-not-found]

    HAS_CPP_OPS = True
except ImportError:
    _cpp_ext = None
    HAS_CPP_OPS = False


def _use_cpp(backend: Backend) -> bool:
    if backend == "auto":
        return HAS_CPP_OPS
    if backend == "cpp":
        if not HAS_CPP_OPS:
            raise RuntimeError("C++20 extension `_cpp_ops` is not built. Run `scripts/build_cpp.py`.")
        return True
    if backend == "python":
        return False
    raise ValueError(f"Unsupported backend: {backend!r} (expected 'auto', 'cpp', or 'python').")


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.5,
    *,
    backend: Backend = "auto",
) -> np.ndarray:
    """Run greedy NMS using the C++20 kernel when available or Python reference."""
    if _use_cpp(backend):
        return _cpp_ext.nms(boxes, scores, iou_threshold)
    return nms_py(boxes, scores, iou_threshold)


def soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    sigma: float = 0.5,
    iou_threshold: float = 0.3,
    score_threshold: float = 0.001,
    method: str = "gaussian",
    *,
    backend: Backend = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Run Soft-NMS (Gaussian or Linear) using C++20 or Python reference."""
    if _use_cpp(backend):
        return _cpp_ext.soft_nms(boxes, scores, sigma, iou_threshold, score_threshold, method)
    return soft_nms_py(boxes, scores, sigma, iou_threshold, score_threshold, method)


def mask_connected_components(
    mask: np.ndarray,
    min_area: int = 1,
    connectivity: int = 8,
    *,
    backend: Backend = "auto",
) -> dict[str, Any]:
    """Filter mask connected components and compute area/centroid/bbox/perimeter."""
    if _use_cpp(backend):
        return _cpp_ext.mask_connected_components(mask, min_area, connectivity)
    return mask_connected_components_py(mask, min_area, connectivity)


def som_greedy_layout(
    boxes: np.ndarray,
    tag_sizes: np.ndarray,
    image_width: int,
    image_height: int,
    *,
    backend: Backend = "auto",
) -> np.ndarray:
    """Compute collision-avoiding Set-of-Mark tag rectangles."""
    if _use_cpp(backend):
        return _cpp_ext.som_greedy_layout(boxes, tag_sizes, image_width, image_height)
    return som_greedy_layout_py(boxes, tag_sizes, image_width, image_height)


__all__ = [
    "HAS_CPP_OPS",
    "Backend",
    "mask_connected_components",
    "mask_connected_components_py",
    "nms",
    "nms_py",
    "soft_nms",
    "soft_nms_py",
    "som_greedy_layout",
    "som_greedy_layout_py",
]
