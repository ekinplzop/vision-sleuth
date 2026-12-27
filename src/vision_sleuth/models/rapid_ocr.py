"""Lightweight OCR wrapper using rapidocr-onnxruntime (zero PaddlePaddle/CUDA conflict)."""

from __future__ import annotations

import importlib.metadata
from typing import Any

import numpy as np


def _detect_rapidocr_version() -> str:
    try:
        return importlib.metadata.version("rapidocr-onnxruntime")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


class RapidOCRTool:
    """Lazy-loadable RapidOCR wrapper executing on CPU ONNXRuntime."""

    tool_name = "rapid_ocr"

    def __init__(self, min_score: float = 0.3) -> None:
        self.default_min_score = float(min_score)
        self._engine: Any = None
        self.model_version = f"rapidocr-onnxruntime:{_detect_rapidocr_version()}"

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        from rapidocr_onnxruntime import RapidOCR

        self._engine = RapidOCR()

    def unload(self) -> None:
        self._engine = None

    def recognize(
        self,
        image: np.ndarray,
        min_score: float | None = None,
    ) -> dict[str, Any]:
        if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
            raise ValueError("Expected OpenCV image as 2D or 3D numpy array")
        self.load()

        threshold = self.default_min_score if min_score is None else float(min_score)
        h, w = image.shape[:2]
        raw_result, _elapse = self._engine(image)

        items: list[dict[str, Any]] = []
        if raw_result:
            for entry in raw_result:
                quad_raw, text, score = entry
                score_f = float(score)
                if score_f < threshold:
                    continue
                quad = [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in quad_raw]
                xs = [pt[0] for pt in quad]
                ys = [pt[1] for pt in quad]
                x0 = max(0.0, min(float(w), min(xs)))
                y0 = max(0.0, min(float(h), min(ys)))
                x1 = max(0.0, min(float(w), max(xs)))
                y1 = max(0.0, min(float(h), max(ys)))
                items.append(
                    {
                        "text": str(text),
                        "score": round(score_f, 5),
                        "quad": quad,
                        "bbox_xyxy": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                    }
                )

        items.sort(key=lambda it: (it["bbox_xyxy"][1], it["bbox_xyxy"][0]))
        full_text = "\n".join(it["text"] for it in items)

        return {
            "tool": self.tool_name,
            "model_version": self.model_version,
            "image_size": [int(w), int(h)],
            "min_score": threshold,
            "items": items,
            "full_text": full_text,
        }
