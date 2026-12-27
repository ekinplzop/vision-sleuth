"""3x3 homogeneous affine Coordinate Provenance Tree.

Tracks pixel-center-aligned 3x3 float64 affine transforms across arbitrarily nested
crop, resize, rotate, and letterbox_pad operations so any point, bbox, polygon, or
binary mask can be projected deterministically between any two nodes (typically
back to the original root image frame).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from vision_sleuth.core.types import BBox

Matrix3x3 = np.ndarray


def _identity() -> Matrix3x3:
    return np.eye(3, dtype=np.float64)


def _crop_matrix(x0: int, y0: int) -> Matrix3x3:
    return np.array(
        [
            [1.0, 0.0, -float(x0)],
            [0.0, 1.0, -float(y0)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _resize_matrix(src_w: int, src_h: int, dst_w: int, dst_h: int) -> Matrix3x3:
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    return np.array(
        [
            [sx, 0.0, 0.5 * (sx - 1.0)],
            [0.0, sy, 0.5 * (sy - 1.0)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _is_right_angle(angle_deg: float) -> int | None:
    nearest = round(angle_deg / 90.0)
    if abs(angle_deg - nearest * 90.0) < 1e-9:
        return int(nearest) % 4
    return None


def _rotate_matrix(
    src_w: int,
    src_h: int,
    angle_deg: float,
    expand: bool = True,
) -> tuple[Matrix3x3, int, int, int | None]:
    """Build clockwise (y-down image coords) rotation matrix.

    Returns `(matrix_from_parent, new_w, new_h, right_angle_k)`.
    """
    right_k = _is_right_angle(angle_deg) if expand else None
    if right_k is not None:
        if right_k == 0:
            return _identity(), src_w, src_h, 0
        if right_k == 1:
            mat = np.array(
                [
                    [0.0, -1.0, float(src_h - 1)],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            return mat, src_h, src_w, 1
        if right_k == 2:
            mat = np.array(
                [
                    [-1.0, 0.0, float(src_w - 1)],
                    [0.0, -1.0, float(src_h - 1)],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            return mat, src_w, src_h, 2
        mat = np.array(
            [
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, float(src_w - 1)],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return mat, src_h, src_w, 3

    theta = math.radians(angle_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    cx = (src_w - 1) / 2.0
    cy = (src_h - 1) / 2.0

    if expand:
        corners = np.array(
            [
                [0.0 - cx, 0.0 - cy],
                [float(src_w - 1) - cx, 0.0 - cy],
                [float(src_w - 1) - cx, float(src_h - 1) - cy],
                [0.0 - cx, float(src_h - 1) - cy],
            ],
            dtype=np.float64,
        )
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        rc = corners @ rot.T
        new_w = int(math.ceil(float(rc[:, 0].max() - rc[:, 0].min()))) + 1
        new_h = int(math.ceil(float(rc[:, 1].max() - rc[:, 1].min()))) + 1
        ncx = (new_w - 1) / 2.0
        ncy = (new_h - 1) / 2.0
    else:
        new_w, new_h = src_w, src_h
        ncx, ncy = cx, cy

    tx = ncx - (c * cx - s * cy)
    ty = ncy - (s * cx + c * cy)
    mat = np.array(
        [
            [c, -s, tx],
            [s, c, ty],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return mat, new_w, new_h, None


def _letterbox_matrix(
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
) -> tuple[Matrix3x3, int, int, int, int]:
    scale = min(float(target_w) / float(src_w), float(target_h) / float(src_h))
    scaled_w = max(1, round(src_w * scale))
    scaled_h = max(1, round(src_h * scale))
    pad_left = (target_w - scaled_w) // 2
    pad_top = (target_h - scaled_h) // 2
    m_resize = _resize_matrix(src_w, src_h, scaled_w, scaled_h)
    m_pad = np.array(
        [
            [1.0, 0.0, float(pad_left)],
            [0.0, 1.0, float(pad_top)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return m_pad @ m_resize, scaled_w, scaled_h, pad_left, pad_top


def _apply_matrix(points: np.ndarray, matrix: Matrix3x3) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected points shape (N, 2), got {pts.shape}")
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    hom = np.concatenate([pts, ones], axis=1)
    transformed = hom @ matrix.T
    w = transformed[:, 2:3]
    if np.any(np.abs(w) < 1e-12):
        raise ValueError("Degenerate homogeneous coordinate encountered during projection")
    return transformed[:, :2] / w


@dataclass
class TransformNode:
    """Single node in a CoordinateProvenanceTree."""

    node_id: str
    parent_id: str | None
    op: str
    width: int
    height: int
    params: dict[str, Any]
    matrix_from_parent: Matrix3x3
    matrix_to_parent: Matrix3x3
    matrix_from_root: Matrix3x3
    matrix_to_root: Matrix3x3
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "op": self.op,
            "width": self.width,
            "height": self.height,
            "params": self.params,
            "matrix_from_parent": self.matrix_from_parent.tolist(),
            "matrix_to_parent": self.matrix_to_parent.tolist(),
            "matrix_from_root": self.matrix_from_root.tolist(),
            "matrix_to_root": self.matrix_to_root.tolist(),
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TransformNode:
        return cls(
            node_id=str(data["node_id"]),
            parent_id=data["parent_id"],
            op=str(data["op"]),
            width=int(data["width"]),
            height=int(data["height"]),
            params=dict(data.get("params", {})),
            matrix_from_parent=np.asarray(data["matrix_from_parent"], dtype=np.float64),
            matrix_to_parent=np.asarray(data["matrix_to_parent"], dtype=np.float64),
            matrix_from_root=np.asarray(data["matrix_from_root"], dtype=np.float64),
            matrix_to_root=np.asarray(data["matrix_to_root"], dtype=np.float64),
            extra=dict(data.get("extra", {})),
        )


class CoordinateProvenanceTree:
    """Tree of chained 3x3 homogeneous affine image coordinate frames."""

    def __init__(self, root_width: int, root_height: int, root_id: str = "root") -> None:
        if root_width <= 0 or root_height <= 0:
            raise ValueError(f"Invalid root image size: ({root_width}, {root_height})")
        self.root_id = root_id
        self._nodes: dict[str, TransformNode] = {}
        self._counter = 0
        eye = _identity()
        self._nodes[root_id] = TransformNode(
            node_id=root_id,
            parent_id=None,
            op="root",
            width=int(root_width),
            height=int(root_height),
            params={},
            matrix_from_parent=eye.copy(),
            matrix_to_parent=eye.copy(),
            matrix_from_root=eye.copy(),
            matrix_to_root=eye.copy(),
        )

    def _next_id(self, prefix: str) -> str:
        while True:
            self._counter += 1
            candidate = f"{prefix}_{self._counter}"
            if candidate not in self._nodes:
                return candidate

    def _register_child(
        self,
        parent_id: str,
        op: str,
        width: int,
        height: int,
        matrix_from_parent: Matrix3x3,
        params: dict[str, Any],
        node_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> TransformNode:
        parent = self.get_node(parent_id)
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid child node dimensions: ({width}, {height})")
        nid = node_id if node_id is not None else self._next_id(op)
        if nid in self._nodes:
            raise ValueError(f"Duplicate node_id: {nid}")
        matrix_to_parent = np.linalg.inv(matrix_from_parent)
        matrix_from_root = matrix_from_parent @ parent.matrix_from_root
        matrix_to_root = parent.matrix_to_root @ matrix_to_parent
        node = TransformNode(
            node_id=nid,
            parent_id=parent_id,
            op=op,
            width=int(width),
            height=int(height),
            params=params,
            matrix_from_parent=matrix_from_parent,
            matrix_to_parent=matrix_to_parent,
            matrix_from_root=matrix_from_root,
            matrix_to_root=matrix_to_root,
            extra=extra or {},
        )
        self._nodes[nid] = node
        return node

    def get_node(self, node_id: str) -> TransformNode:
        if node_id not in self._nodes:
            raise KeyError(f"Unknown provenance node: {node_id}")
        return self._nodes[node_id]

    @property
    def nodes(self) -> dict[str, TransformNode]:
        return dict(self._nodes)

    def get_lineage(self, node_id: str) -> list[str]:
        lineage: list[str] = []
        cur: str | None = node_id
        while cur is not None:
            node = self.get_node(cur)
            lineage.append(cur)
            cur = node.parent_id
        lineage.reverse()
        return lineage

    def add_crop(
        self,
        parent_id: str,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        node_id: str | None = None,
    ) -> TransformNode:
        parent = self.get_node(parent_id)
        x0_i, y0_i, x1_i, y1_i = int(x0), int(y0), int(x1), int(y1)
        if not (0 <= x0_i < x1_i <= parent.width and 0 <= y0_i < y1_i <= parent.height):
            raise ValueError(
                f"Crop ({x0_i}, {y0_i}, {x1_i}, {y1_i}) out of bounds for "
                f"parent ({parent.width}, {parent.height})"
            )
        mat = _crop_matrix(x0_i, y0_i)
        return self._register_child(
            parent_id=parent_id,
            op="crop",
            width=x1_i - x0_i,
            height=y1_i - y0_i,
            matrix_from_parent=mat,
            params={"x0": x0_i, "y0": y0_i, "x1": x1_i, "y1": y1_i},
            node_id=node_id,
        )

    def add_resize(
        self,
        parent_id: str,
        new_width: int,
        new_height: int,
        node_id: str | None = None,
    ) -> TransformNode:
        parent = self.get_node(parent_id)
        nw, nh = int(new_width), int(new_height)
        if nw <= 0 or nh <= 0:
            raise ValueError(f"Resize dimensions must be positive: ({nw}, {nh})")
        mat = _resize_matrix(parent.width, parent.height, nw, nh)
        return self._register_child(
            parent_id=parent_id,
            op="resize",
            width=nw,
            height=nh,
            matrix_from_parent=mat,
            params={"new_width": nw, "new_height": nh},
            node_id=node_id,
        )

    def add_rotate(
        self,
        parent_id: str,
        angle_deg: float,
        expand: bool = True,
        node_id: str | None = None,
    ) -> TransformNode:
        parent = self.get_node(parent_id)
        mat, nw, nh, right_k = _rotate_matrix(parent.width, parent.height, float(angle_deg), expand)
        return self._register_child(
            parent_id=parent_id,
            op="rotate",
            width=nw,
            height=nh,
            matrix_from_parent=mat,
            params={"angle_deg": float(angle_deg), "expand": bool(expand)},
            node_id=node_id,
            extra={"right_angle_k": right_k},
        )

    def add_letterbox_pad(
        self,
        parent_id: str,
        target_width: int,
        target_height: int,
        node_id: str | None = None,
    ) -> TransformNode:
        parent = self.get_node(parent_id)
        tw, th = int(target_width), int(target_height)
        if tw <= 0 or th <= 0:
            raise ValueError(f"Target dimensions must be positive: ({tw}, {th})")
        mat, scaled_w, scaled_h, pad_left, pad_top = _letterbox_matrix(
            parent.width, parent.height, tw, th
        )
        return self._register_child(
            parent_id=parent_id,
            op="letterbox_pad",
            width=tw,
            height=th,
            matrix_from_parent=mat,
            params={"target_width": tw, "target_height": th},
            node_id=node_id,
            extra={
                "scaled_width": scaled_w,
                "scaled_height": scaled_h,
                "pad_left": pad_left,
                "pad_top": pad_top,
            },
        )

    def transform_matrix(self, src_id: str, dst_id: str) -> Matrix3x3:
        src = self.get_node(src_id)
        dst = self.get_node(dst_id)
        return dst.matrix_from_root @ src.matrix_to_root

    def project_points(
        self,
        points: np.ndarray | list[tuple[float, float]],
        src_id: str,
        dst_id: str | None = None,
    ) -> np.ndarray:
        target_id = dst_id if dst_id is not None else self.root_id
        mat = self.transform_matrix(src_id, target_id)
        return _apply_matrix(np.asarray(points, dtype=np.float64), mat)

    def project_point(
        self,
        x: float,
        y: float,
        src_id: str,
        dst_id: str | None = None,
    ) -> tuple[float, float]:
        out = self.project_points([(float(x), float(y))], src_id, dst_id)
        return (float(out[0, 0]), float(out[0, 1]))

    def project_bbox_as_polygon(
        self,
        bbox: BBox | tuple[float, float, float, float],
        src_id: str,
        dst_id: str | None = None,
    ) -> np.ndarray:
        x0, y0, x1, y1 = bbox.as_tuple() if isinstance(bbox, BBox) else bbox
        corners = np.array(
            [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
            dtype=np.float64,
        )
        return self.project_points(corners, src_id, dst_id)

    def project_bbox(
        self,
        bbox: BBox | tuple[float, float, float, float],
        src_id: str,
        dst_id: str | None = None,
        clip: bool = True,
    ) -> BBox:
        target_id = dst_id if dst_id is not None else self.root_id
        target_node = self.get_node(target_id)
        poly = self.project_bbox_as_polygon(bbox, src_id, target_id)
        out = BBox(
            x0=float(poly[:, 0].min()),
            y0=float(poly[:, 1].min()),
            x1=float(poly[:, 0].max()),
            y1=float(poly[:, 1].max()),
            label=bbox.label if isinstance(bbox, BBox) else None,
            score=bbox.score if isinstance(bbox, BBox) else None,
        )
        if clip:
            return out.clamped(target_node.width, target_node.height)
        return out

    def project_polygon(
        self,
        polygon: np.ndarray | list[tuple[float, float]],
        src_id: str,
        dst_id: str | None = None,
        clip: bool = False,
    ) -> np.ndarray:
        target_id = dst_id if dst_id is not None else self.root_id
        pts = self.project_points(polygon, src_id, target_id)
        if clip:
            target_node = self.get_node(target_id)
            pts[:, 0] = np.clip(pts[:, 0], 0.0, float(target_node.width - 1))
            pts[:, 1] = np.clip(pts[:, 1], 0.0, float(target_node.height - 1))
        return pts

    def project_mask(
        self,
        mask: np.ndarray,
        src_id: str,
        dst_id: str | None = None,
        threshold: float = 0.5,
    ) -> np.ndarray:
        src_node = self.get_node(src_id)
        target_id = dst_id if dst_id is not None else self.root_id
        dst_node = self.get_node(target_id)
        if mask.shape[:2] != (src_node.height, src_node.width):
            raise ValueError(
                f"Mask shape {mask.shape[:2]} does not match node {src_id} "
                f"({src_node.height}, {src_node.width})"
            )
        mat = self.transform_matrix(src_id, target_id)
        warped = cv2.warpAffine(
            mask.astype(np.float32),
            mat[:2, :],
            (dst_node.width, dst_node.height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        return (warped >= threshold).astype(np.uint8)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_id": self.root_id,
            "counter": self._counter,
            "nodes": {nid: node.to_dict() for nid, node in self._nodes.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CoordinateProvenanceTree:
        root_id = str(data["root_id"])
        nodes_raw = data["nodes"]
        root_data = nodes_raw[root_id]
        tree = cls(
            root_width=int(root_data["width"]),
            root_height=int(root_data["height"]),
            root_id=root_id,
        )
        tree._counter = int(data.get("counter", 0))
        tree._nodes = {str(nid): TransformNode.from_dict(nd) for nid, nd in nodes_raw.items()}
        return tree
