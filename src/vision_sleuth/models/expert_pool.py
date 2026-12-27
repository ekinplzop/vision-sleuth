"""Lazy-loading local visual expert pool with SHA256 caching and provenance projection."""

from __future__ import annotations

import copy
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from vision_sleuth.core.provenance import CoordinateProvenanceTree
from vision_sleuth.core.vram_monitor import clear_cuda_cache, get_vram_snapshot
from vision_sleuth.models.grounding_dino import GroundingDINOTool
from vision_sleuth.models.rapid_ocr import RapidOCRTool
from vision_sleuth.models.sam2_seg import SAM2Tool
from vision_sleuth.tools.cache import ToolCache, decode_mask, hash_image, make_cache_key


def _attach_detect_provenance(
    payload: dict[str, Any],
    tree: CoordinateProvenanceTree,
    node_id: str,
) -> dict[str, Any]:
    out = copy.deepcopy(payload)
    out["node_id"] = node_id
    for det in out.get("detections", []):
        box = det["bbox_xyxy"]
        root_box = tree.project_bbox(tuple(box), node_id, tree.root_id, clip=True)
        det["root_bbox_xyxy"] = [
            round(root_box.x0, 2),
            round(root_box.y0, 2),
            round(root_box.x1, 2),
            round(root_box.y1, 2),
        ]
    return out


def _attach_segment_provenance(
    payload: dict[str, Any],
    tree: CoordinateProvenanceTree,
    node_id: str,
) -> dict[str, Any]:
    out = copy.deepcopy(payload)
    out["node_id"] = node_id
    for seg in out.get("segments", []):
        if seg.get("bbox_xyxy") is not None:
            rbox = tree.project_bbox(tuple(seg["bbox_xyxy"]), node_id, tree.root_id, clip=True)
            seg["root_bbox_xyxy"] = [
                round(rbox.x0, 2),
                round(rbox.y0, 2),
                round(rbox.x1, 2),
                round(rbox.y1, 2),
            ]
        else:
            seg["root_bbox_xyxy"] = None

        if seg.get("centroid") is not None:
            rx, ry = tree.project_point(
                float(seg["centroid"][0]),
                float(seg["centroid"][1]),
                node_id,
                tree.root_id,
            )
            seg["root_centroid"] = [round(rx, 2), round(ry, 2)]
        else:
            seg["root_centroid"] = None

        if seg.get("mask") is not None:
            local_mask = decode_mask(seg["mask"])
            root_mask = tree.project_mask(local_mask, node_id, tree.root_id, threshold=0.5)
            seg["root_area_px"] = int(root_mask.sum())
    return out


def _attach_ocr_provenance(
    payload: dict[str, Any],
    tree: CoordinateProvenanceTree,
    node_id: str,
) -> dict[str, Any]:
    out = copy.deepcopy(payload)
    out["node_id"] = node_id
    for item in out.get("items", []):
        rbox = tree.project_bbox(tuple(item["bbox_xyxy"]), node_id, tree.root_id, clip=True)
        item["root_bbox_xyxy"] = [
            round(rbox.x0, 2),
            round(rbox.y0, 2),
            round(rbox.x1, 2),
            round(rbox.y1, 2),
        ]
        rquad = tree.project_polygon(item["quad"], node_id, tree.root_id, clip=True)
        item["root_quad"] = [[round(float(x), 2), round(float(y), 2)] for x, y in rquad]
    return out


class ExpertPool:
    """Manages lazy loading, warmup, VRAM reporting, caching, and unloading of visual experts."""

    def __init__(
        self,
        cache_dir: str | Path = ".cache/tool_cache",
        cache: ToolCache | None = None,
        dino: Any | None = None,
        sam2: Any | None = None,
        ocr: Any | None = None,
        device: str | None = None,
        dtype: str = "bfloat16",
    ) -> None:
        self.cache = cache if cache is not None else ToolCache(cache_dir=cache_dir)
        self._dino = dino if dino is not None else GroundingDINOTool(device=device, dtype=dtype)
        self._sam2 = sam2 if sam2 is not None else SAM2Tool(device=device, dtype=dtype)
        self._ocr = ocr if ocr is not None else RapidOCRTool()

    @property
    def experts(self) -> dict[str, Any]:
        return {
            "grounding_dino": self._dino,
            "sam2": self._sam2,
            "rapid_ocr": self._ocr,
        }

    def loaded_tools(self) -> list[str]:
        return [name for name, expert in self.experts.items() if getattr(expert, "is_loaded", False)]

    def vram_status(self) -> dict[str, Any]:
        snap = get_vram_snapshot()
        return {
            **snap.to_dict(),
            "loaded_tools": self.loaded_tools(),
        }

    def warmup(self, tools: Sequence[str] = ("grounding_dino", "sam2", "rapid_ocr")) -> dict[str, float]:
        """Load requested tools eagerly and run a tiny dummy warmup pass."""
        dummy = np.zeros((128, 128, 3), dtype=np.uint8)
        timings: dict[str, float] = {}
        for name in tools:
            t0 = time.perf_counter()
            if name == "grounding_dino":
                self._dino.detect(dummy, "object.", box_threshold=0.9, text_threshold=0.9)
            elif name == "sam2":
                self._sam2.segment(dummy, boxes=[[16.0, 16.0, 96.0, 96.0]])
            elif name == "rapid_ocr":
                self._ocr.recognize(dummy, min_score=0.9)
            else:
                raise KeyError(f"Unknown expert tool: {name}")
            timings[name] = round((time.perf_counter() - t0) * 1000.0, 2)
        return timings

    def unload(self, names: Sequence[str] | None = None) -> dict[str, Any]:
        targets = list(names) if names is not None else list(self.experts.keys())
        for name in targets:
            expert = self.experts.get(name)
            if expert is None:
                raise KeyError(f"Unknown expert tool: {name}")
            if hasattr(expert, "unload"):
                expert.unload()
        clear_cuda_cache()
        return self.vram_status()

    def _run_cached(
        self,
        tool_name: str,
        model_version: str,
        image: np.ndarray,
        params: dict[str, Any],
        compute_fn: Any,
        use_cache: bool,
    ) -> tuple[dict[str, Any], str, str, float]:
        t0 = time.perf_counter()
        img_sha = hash_image(image)
        cache_key = make_cache_key(tool_name, model_version, img_sha, params)

        if use_cache:
            cached, tier = self.cache.get(cache_key, tool_name=tool_name)
            if cached is not None and tier is not None:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return cached, cache_key, tier, elapsed_ms

        result = compute_fn()
        if use_cache:
            self.cache.put(cache_key, tool_name, result)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return result, cache_key, "miss", elapsed_ms

    def detect(
        self,
        image: np.ndarray,
        text_prompt: str | list[str],
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        max_detections: int = 50,
        use_cache: bool = True,
        tree: CoordinateProvenanceTree | None = None,
        node_id: str = "root",
    ) -> dict[str, Any]:
        prompt_key = text_prompt if isinstance(text_prompt, str) else list(text_prompt)
        params = {
            "text_prompt": prompt_key,
            "box_threshold": round(float(box_threshold), 6),
            "text_threshold": round(float(text_threshold), 6),
            "max_detections": int(max_detections),
        }
        raw, key, tier, elapsed_ms = self._run_cached(
            tool_name="grounding_dino",
            model_version=self._dino.model_version,
            image=image,
            params=params,
            compute_fn=lambda: self._dino.detect(
                image,
                text_prompt=text_prompt,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                max_detections=max_detections,
            ),
            use_cache=use_cache,
        )
        out = _attach_detect_provenance(raw, tree, node_id) if tree is not None else copy.deepcopy(raw)
        out["_meta"] = {
            "cache_key": key,
            "cache_tier": tier,
            "latency_ms": round(elapsed_ms, 3),
        }
        return out

    def segment(
        self,
        image: np.ndarray,
        boxes: Sequence[Sequence[float]] | None = None,
        points: Sequence[Sequence[float]] | None = None,
        point_labels: Sequence[int] | None = None,
        multimask_output: bool = True,
        use_cache: bool = True,
        tree: CoordinateProvenanceTree | None = None,
        node_id: str = "root",
    ) -> dict[str, Any]:
        norm_boxes = [[round(float(x), 3) for x in b] for b in boxes] if boxes else None
        norm_pts = [[round(float(x), 3) for x in p] for p in points] if points else None
        norm_lbls = [int(lbl) for lbl in point_labels] if point_labels is not None else None
        params = {
            "boxes": norm_boxes,
            "points": norm_pts,
            "point_labels": norm_lbls,
            "multimask_output": bool(multimask_output),
        }
        raw, key, tier, elapsed_ms = self._run_cached(
            tool_name="sam2",
            model_version=self._sam2.model_version,
            image=image,
            params=params,
            compute_fn=lambda: self._sam2.segment(
                image,
                boxes=boxes,
                points=points,
                point_labels=point_labels,
                multimask_output=multimask_output,
            ),
            use_cache=use_cache,
        )
        out = (
            _attach_segment_provenance(raw, tree, node_id)
            if tree is not None
            else copy.deepcopy(raw)
        )
        out["_meta"] = {
            "cache_key": key,
            "cache_tier": tier,
            "latency_ms": round(elapsed_ms, 3),
        }
        return out

    def ocr(
        self,
        image: np.ndarray,
        min_score: float = 0.3,
        use_cache: bool = True,
        tree: CoordinateProvenanceTree | None = None,
        node_id: str = "root",
    ) -> dict[str, Any]:
        params = {"min_score": round(float(min_score), 6)}
        raw, key, tier, elapsed_ms = self._run_cached(
            tool_name="rapid_ocr",
            model_version=self._ocr.model_version,
            image=image,
            params=params,
            compute_fn=lambda: self._ocr.recognize(image, min_score=min_score),
            use_cache=use_cache,
        )
        out = _attach_ocr_provenance(raw, tree, node_id) if tree is not None else copy.deepcopy(raw)
        out["_meta"] = {
            "cache_key": key,
            "cache_tier": tier,
            "latency_ms": round(elapsed_ms, 3),
        }
        return out
