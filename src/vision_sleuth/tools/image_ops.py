"""Provenance-tracked image manipulation tools and visual overlays."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import cv2
import numpy as np

from vision_sleuth.core.provenance import CoordinateProvenanceTree
from vision_sleuth.core.types import BBox, ImageOpResult


def _validate_image(image: np.ndarray) -> tuple[int, int]:
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("Expected image as 2D (H, W) or 3D (H, W, C) numpy array")
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image dimensions: ({w}, {h})")
    return h, w


def _bbox_tuple(bbox: BBox | Sequence[float]) -> tuple[float, float, float, float]:
    if isinstance(bbox, BBox):
        return bbox.as_tuple()
    if len(bbox) != 4:
        raise ValueError(f"Expected 4-element bbox, got {bbox}")
    return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))


def _rect_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter == 0:
        return 0.0
    area_a = max(0, ax1 - ax0) * max(0, ay1 - ay0)
    area_b = max(0, bx1 - bx0) * max(0, by1 - by0)
    return float(inter) / float(area_a + area_b - inter)


def _rect_overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    return max(0, ix1 - ix0) * max(0, iy1 - iy0)


def resize_image(
    image: np.ndarray,
    tree: CoordinateProvenanceTree,
    parent_node_id: str,
    new_width: int,
    new_height: int,
    node_id: str | None = None,
) -> ImageOpResult:
    h, w = _validate_image(image)
    nw, nh = int(new_width), int(new_height)
    interp = cv2.INTER_AREA if (nw < w or nh < h) else cv2.INTER_LINEAR
    resized = cv2.resize(image, (nw, nh), interpolation=interp)
    node = tree.add_resize(parent_node_id, nw, nh, node_id=node_id)
    return ImageOpResult(
        image=resized,
        node_id=node.node_id,
        parent_node_id=parent_node_id,
        op=node.op,
        width=nw,
        height=nh,
        params=node.params,
    )


def foveated_overview(
    image: np.ndarray,
    tree: CoordinateProvenanceTree,
    parent_node_id: str = "root",
    max_side: int = 768,
    node_id: str | None = None,
) -> ImageOpResult:
    h, w = _validate_image(image)
    long_side = max(w, h)
    if long_side <= max_side:
        return resize_image(image, tree, parent_node_id, w, h, node_id=node_id)
    scale = float(max_side) / float(long_side)
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    return resize_image(image, tree, parent_node_id, nw, nh, node_id=node_id)


def crop_and_zoom(
    image: np.ndarray,
    tree: CoordinateProvenanceTree,
    parent_node_id: str,
    bbox: BBox | Sequence[float],
    max_side: int = 1024,
    normalized: bool = False,
    node_id: str | None = None,
) -> ImageOpResult:
    h, w = _validate_image(image)
    x0, y0, x1, y1 = _bbox_tuple(bbox)
    if normalized:
        x0, x1 = x0 * w, x1 * w
        y0, y1 = y0 * h, y1 * h

    # Clamp to valid integer slice bounds with at least 1x1 size.
    x0_i = max(0, min(w - 1, int(np.floor(x0))))
    y0_i = max(0, min(h - 1, int(np.floor(y0))))
    x1_i = max(x0_i + 1, min(w, int(np.ceil(x1))))
    y1_i = max(y0_i + 1, min(h, int(np.ceil(y1))))

    cropped = image[y0_i:y1_i, x0_i:x1_i].copy()
    ch, cw = cropped.shape[:2]

    crop_node_id = f"{node_id}_crop" if node_id and max(cw, ch) > max_side else node_id
    crop_node = tree.add_crop(parent_node_id, x0_i, y0_i, x1_i, y1_i, node_id=crop_node_id)

    if max(cw, ch) > max_side:
        scale = float(max_side) / float(max(cw, ch))
        nw = max(1, round(cw * scale))
        nh = max(1, round(ch * scale))
        resized = cv2.resize(cropped, (nw, nh), interpolation=cv2.INTER_AREA)
        resize_node = tree.add_resize(crop_node.node_id, nw, nh, node_id=node_id)
        return ImageOpResult(
            image=resized,
            node_id=resize_node.node_id,
            parent_node_id=crop_node.node_id,
            op="crop_and_zoom",
            width=nw,
            height=nh,
            params={
                "crop": crop_node.params,
                "resize": resize_node.params,
                "max_side": int(max_side),
            },
        )

    return ImageOpResult(
        image=cropped,
        node_id=crop_node.node_id,
        parent_node_id=parent_node_id,
        op="crop_and_zoom",
        width=cw,
        height=ch,
        params={"crop": crop_node.params, "max_side": int(max_side)},
    )


def letterbox_pad_image(
    image: np.ndarray,
    tree: CoordinateProvenanceTree,
    parent_node_id: str,
    target_width: int,
    target_height: int,
    pad_value: int | tuple[int, int, int] = 0,
    node_id: str | None = None,
) -> ImageOpResult:
    _validate_image(image)
    tw, th = int(target_width), int(target_height)
    node = tree.add_letterbox_pad(parent_node_id, tw, th, node_id=node_id)
    sw = int(node.extra["scaled_width"])
    sh = int(node.extra["scaled_height"])
    pad_left = int(node.extra["pad_left"])
    pad_top = int(node.extra["pad_top"])

    h, w = image.shape[:2]
    interp = cv2.INTER_AREA if (sw < w or sh < h) else cv2.INTER_LINEAR
    resized = cv2.resize(image, (sw, sh), interpolation=interp)

    if image.ndim == 2:
        canvas = np.full((th, tw), pad_value, dtype=image.dtype)
    else:
        canvas = np.full((th, tw, image.shape[2]), pad_value, dtype=image.dtype)
    canvas[pad_top : pad_top + sh, pad_left : pad_left + sw] = resized

    return ImageOpResult(
        image=canvas,
        node_id=node.node_id,
        parent_node_id=parent_node_id,
        op=node.op,
        width=tw,
        height=th,
        params={**node.params, **node.extra},
    )


def rotate_image(
    image: np.ndarray,
    tree: CoordinateProvenanceTree,
    parent_node_id: str,
    angle_deg: float,
    expand: bool = True,
    border_value: int | tuple[int, int, int] = (0, 0, 0),
    node_id: str | None = None,
) -> ImageOpResult:
    _validate_image(image)
    node = tree.add_rotate(parent_node_id, angle_deg, expand=expand, node_id=node_id)
    right_k = node.extra.get("right_angle_k")

    if right_k is not None:
        if right_k == 0:
            rotated = image.copy()
        elif right_k == 1:
            rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif right_k == 2:
            rotated = cv2.rotate(image, cv2.ROTATE_180)
        else:
            rotated = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        bval: Any = border_value
        if image.ndim == 2 and isinstance(border_value, tuple):
            bval = border_value[0]
        rotated = cv2.warpAffine(
            image,
            node.matrix_from_parent[:2, :],
            (node.width, node.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=bval,
        )

    return ImageOpResult(
        image=rotated,
        node_id=node.node_id,
        parent_node_id=parent_node_id,
        op=node.op,
        width=node.width,
        height=node.height,
        params=node.params,
    )


def enhance_contrast(
    image: np.ndarray,
    method: str = "clahe",
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    sharpen_strength: float = 0.0,
) -> np.ndarray:
    _validate_image(image)
    out = image.copy()

    if method == "clahe":
        clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
        if out.ndim == 2:
            out = clahe.apply(out)
        else:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    elif method == "none":
        pass
    else:
        raise ValueError(f"Unsupported enhance_contrast method: {method}")

    if sharpen_strength > 0.0:
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2)
        out = cv2.addWeighted(
            out,
            1.0 + float(sharpen_strength),
            blurred,
            -float(sharpen_strength),
            0.0,
        )

    return out


def _col_label(idx: int) -> str:
    label = ""
    n = idx
    while True:
        label = chr(ord("A") + (n % 26)) + label
        n = n // 26 - 1
        if n < 0:
            break
    return label


def draw_coord_grid(
    image: np.ndarray,
    rows: int = 4,
    cols: int = 4,
    normalized_labels: bool = True,
    color: tuple[int, int, int] = (0, 255, 255),
    alpha: float = 0.45,
) -> np.ndarray:
    h, w = _validate_image(image)
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive")
    base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    overlay = base.copy()

    for r in range(1, rows):
        y = round(r * h / rows)
        cv2.line(overlay, (0, y), (w - 1, y), color, 1, cv2.LINE_AA)
    for c in range(1, cols):
        x = round(c * w / cols)
        cv2.line(overlay, (x, 0), (x, h - 1), color, 1, cv2.LINE_AA)

    blended = cv2.addWeighted(overlay, float(alpha), base, 1.0 - float(alpha), 0.0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.35, min(0.7, min(w, h) / 1000.0))

    for r in range(rows):
        for c in range(cols):
            cx = int(c * w / cols) + 6
            cy = int(r * h / rows) + 18
            cell_id = f"{_col_label(c)}{r + 1}"
            text = f"{cell_id} ({c / cols:.2f},{r / rows:.2f})" if normalized_labels else cell_id
            cv2.putText(blended, text, (cx, min(h - 4, cy)), font, scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(blended, text, (cx, min(h - 4, cy)), font, scale, color, 1, cv2.LINE_AA)

    return blended


_SOM_PALETTE: tuple[tuple[int, int, int], ...] = (
    (66, 133, 244),
    (219, 68, 55),
    (244, 180, 0),
    (15, 157, 88),
    (171, 71, 188),
    (0, 172, 193),
    (255, 112, 67),
    (124, 179, 66),
)


def overlay_som(
    image: np.ndarray,
    boxes: Sequence[BBox | Sequence[float]],
    labels: Sequence[str] | None = None,
    start_id: int = 1,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Overlay Set-of-Mark numeric IDs with greedy collision-avoidance placement."""
    h, w = _validate_image(image)
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(0.75, min(w, h) / 1000.0))
    thickness = 1

    placed_tags: list[tuple[int, int, int, int]] = []
    markers: list[dict[str, Any]] = []

    for idx, raw_box in enumerate(boxes):
        som_id = start_id + idx
        x0_f, y0_f, x1_f, y1_f = _bbox_tuple(raw_box)
        x0 = max(0, min(w - 1, int(round(x0_f))))
        y0 = max(0, min(h - 1, int(round(y0_f))))
        x1 = max(x0 + 1, min(w, int(round(x1_f))))
        y1 = max(y0 + 1, min(h, int(round(y1_f))))
        color = _SOM_PALETTE[idx % len(_SOM_PALETTE)]

        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), color, 2, cv2.LINE_AA)

        tag_text = str(som_id)
        (tw, th), baseline = cv2.getTextSize(tag_text, font, font_scale, thickness)
        pad = 3
        bw = tw + 2 * pad
        bh = th + baseline + 2 * pad

        candidates = [
            (x0, y0 - bh),  # above top-left
            (x0, y0),  # inside top-left
            (x1 - bw, y0 - bh),  # above top-right
            (x0, y1),  # below bottom-left
            (x1 - bw, y1),  # below bottom-right
            (x1 - bw, y0),  # inside top-right
            (x0, y1 - bh),  # inside bottom-left
            (x1 - bw, y1 - bh),  # inside bottom-right
            (max(0, (x0 + x1 - bw) // 2), max(0, (y0 + y1 - bh) // 2)),  # center
        ]
        # Extra staggered shifts for extremely dense clusters
        for step in range(1, 5):
            candidates.append((x0 + step * (bw + 2), max(0, y0 - bh)))
            candidates.append((x0, y0 + step * (bh + 2)))
            candidates.append((x0, max(0, y0 - (step + 1) * (bh + 2))))

        best_rect: tuple[int, int, int, int] | None = None
        best_cost = float("inf")
        for cand_x, cand_y in candidates:
            cx0 = max(0, min(w - bw, cand_x))
            cy0 = max(0, min(h - bh, cand_y))
            rect = (cx0, cy0, cx0 + bw, cy0 + bh)
            overlap = sum(_rect_overlap_area(rect, prev) for prev in placed_tags)
            dist = abs(cx0 - x0) + abs(cy0 - y0)
            cost = overlap * 100.0 + dist * 0.05
            if cost < best_cost:
                best_cost = cost
                best_rect = rect
                if overlap == 0 and dist <= bh + 2:
                    break

        assert best_rect is not None
        tx0, ty0, tx1, ty1 = best_rect
        placed_tags.append(best_rect)

        cv2.rectangle(canvas, (tx0, ty0), (tx1, ty1), color, -1)
        cv2.rectangle(canvas, (tx0, ty0), (tx1, ty1), (255, 255, 255), 1)
        cv2.putText(
            canvas,
            tag_text,
            (tx0 + pad, ty0 + pad + th),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

        label_text = None
        if labels is not None and idx < len(labels):
            label_text = str(labels[idx])
        elif isinstance(raw_box, BBox):
            label_text = raw_box.label

        markers.append(
            {
                "id": som_id,
                "bbox": [x0_f, y0_f, x1_f, y1_f],
                "tag_rect": list(best_rect),
                "label": label_text,
            }
        )

    return canvas, markers
