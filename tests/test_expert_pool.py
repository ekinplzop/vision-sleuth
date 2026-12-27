"""CPU-safe unit tests for ExpertPool lifecycle, caching, and provenance projection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from vision_sleuth.core.provenance import CoordinateProvenanceTree
from vision_sleuth.models.expert_pool import ExpertPool
from vision_sleuth.tools.cache import canonical_digest, encode_mask


class _FakeDino:
    model_version = "fake-dino:1"

    def __init__(self) -> None:
        self.calls = 0
        self.is_loaded = False

    def detect(self, image: np.ndarray, text_prompt: str | list[str], **kwargs: Any) -> dict[str, Any]:
        self.is_loaded = True
        self.calls += 1
        return {
            "tool": "grounding_dino",
            "model_version": self.model_version,
            "image_size": [int(image.shape[1]), int(image.shape[0])],
            "prompt": str(text_prompt),
            "detections": [
                {
                    "bbox_xyxy": [10.0, 20.0, 60.0, 70.0],
                    "bbox_norm": [0.1, 0.2, 0.6, 0.7],
                    "label": "car",
                    "score": 0.91,
                }
            ],
        }

    def unload(self) -> None:
        self.is_loaded = False


class _FakeSAM2:
    model_version = "fake-sam2:1"

    def __init__(self) -> None:
        self.calls = 0
        self.is_loaded = False

    def segment(self, image: np.ndarray, **kwargs: Any) -> dict[str, Any]:
        self.is_loaded = True
        self.calls += 1
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        mask[20:40, 10:30] = 1
        return {
            "tool": "sam2",
            "model_version": self.model_version,
            "image_size": [int(image.shape[1]), int(image.shape[0])],
            "segments": [
                {
                    "prompt_index": 0,
                    "iou_score": 0.95,
                    "area_px": int(mask.sum()),
                    "area_ratio": float(mask.sum()) / float(mask.size),
                    "centroid": [19.5, 29.5],
                    "bbox_xyxy": [10.0, 20.0, 30.0, 40.0],
                    "mask": encode_mask(mask),
                }
            ],
        }

    def unload(self) -> None:
        self.is_loaded = False


class _FakeOCR:
    model_version = "fake-ocr:1"

    def __init__(self) -> None:
        self.calls = 0
        self.is_loaded = False

    def recognize(self, image: np.ndarray, **kwargs: Any) -> dict[str, Any]:
        self.is_loaded = True
        self.calls += 1
        return {
            "tool": "rapid_ocr",
            "model_version": self.model_version,
            "image_size": [int(image.shape[1]), int(image.shape[0])],
            "items": [
                {
                    "text": "EXIT 42",
                    "score": 0.98,
                    "quad": [[10.0, 10.0], [50.0, 10.0], [50.0, 24.0], [10.0, 24.0]],
                    "bbox_xyxy": [10.0, 10.0, 50.0, 24.0],
                }
            ],
            "full_text": "EXIT 42",
        }

    def unload(self) -> None:
        self.is_loaded = False


def test_expert_pool_lazy_load_cache_and_provenance(tmp_path: Path) -> None:
    dino, sam2, ocr = _FakeDino(), _FakeSAM2(), _FakeOCR()
    pool = ExpertPool(cache_dir=tmp_path / "cache", dino=dino, sam2=sam2, ocr=ocr)

    assert pool.loaded_tools() == []

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    tree = CoordinateProvenanceTree(400, 300)
    crop = tree.add_crop("root", 100, 50, 200, 150)

    d1 = pool.detect(img, "car", tree=tree, node_id=crop.node_id)
    assert d1["_meta"]["cache_tier"] == "miss"
    assert d1["detections"][0]["root_bbox_xyxy"] == [110.0, 70.0, 160.0, 120.0]
    assert dino.calls == 1

    # Repeat call hits L1 and stays identical
    d2 = pool.detect(img, "car", tree=tree, node_id=crop.node_id)
    assert d2["_meta"]["cache_tier"] == "l1"
    assert dino.calls == 1
    assert canonical_digest(d1["detections"]) == canonical_digest(d2["detections"])

    # Segment & OCR provenance back-projection
    s1 = pool.segment(img, boxes=[[10, 20, 30, 40]], tree=tree, node_id=crop.node_id)
    assert s1["segments"][0]["root_bbox_xyxy"] == [110.0, 70.0, 130.0, 90.0]
    assert s1["segments"][0]["root_centroid"] == [119.5, 79.5]
    assert s1["segments"][0]["root_area_px"] == 400

    o1 = pool.ocr(img, tree=tree, node_id=crop.node_id)
    assert o1["items"][0]["root_bbox_xyxy"] == [110.0, 60.0, 150.0, 74.0]
    assert o1["items"][0]["root_quad"][0] == [110.0, 60.0]

    assert set(pool.loaded_tools()) == {"grounding_dino", "sam2", "rapid_ocr"}
    pool.unload()
    assert pool.loaded_tools() == []
