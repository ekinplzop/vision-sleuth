"""Open-vocabulary object detection via HuggingFace GroundingDINO (pure PyTorch)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vision_sleuth.core.vram_monitor import clear_cuda_cache

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_MODEL_ID = "IDEA-Research/grounding-dino-base"
LOCAL_MODEL_DIR = REPO_ROOT / "models" / "grounding-dino-base"


def _normalize_prompt(text_prompt: str | list[str]) -> str:
    if isinstance(text_prompt, list):
        parts = [str(p).strip().lower().rstrip(".") for p in text_prompt if str(p).strip()]
    else:
        raw = str(text_prompt).replace(",", ".")
        parts = [p.strip().lower().rstrip(".") for p in raw.split(".") if p.strip()]
    if not parts:
        raise ValueError("GroundingDINO text_prompt must contain at least one label")
    return ". ".join(parts) + "."


def _resolve_model_source(model_id: str | Path | None) -> tuple[str, str]:
    if model_id is None:
        if (LOCAL_MODEL_DIR / "model.safetensors").is_file():
            return str(LOCAL_MODEL_DIR), DEFAULT_MODEL_ID
        return DEFAULT_MODEL_ID, DEFAULT_MODEL_ID
    src = str(model_id)
    return src, Path(src).name if Path(src).is_dir() else src


class GroundingDINOTool:
    """Lazy-loadable pure-PyTorch GroundingDINO detector (no C++ ms_deform_attn)."""

    tool_name = "grounding_dino"

    def __init__(
        self,
        model_id: str | Path | None = None,
        device: str | None = None,
        dtype: str = "bfloat16",
    ) -> None:
        source, version = _resolve_model_source(model_id)
        self.model_source = source
        self.model_version = f"{version}:{dtype}"
        self._requested_device = device
        self._requested_dtype = dtype
        self._processor: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._dtype: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        if self._requested_device is not None:
            dev = self._requested_device
        else:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = dev

        if dev.startswith("cuda"):
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float16": torch.float16,
                "fp16": torch.float16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }
            self._dtype = dtype_map.get(self._requested_dtype.lower(), torch.bfloat16)
        else:
            self._dtype = torch.float32

        self._processor = AutoProcessor.from_pretrained(self.model_source)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_source,
            dtype=self._dtype,
        ).to(dev)
        self._model.eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        clear_cuda_cache()

    def detect(
        self,
        image: np.ndarray,
        text_prompt: str | list[str],
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        max_detections: int = 50,
    ) -> dict[str, Any]:
        if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
            raise ValueError("Expected OpenCV image as 2D or 3D numpy array")
        self.load()

        import torch
        from PIL import Image

        prompt = _normalize_prompt(text_prompt)
        h, w = image.shape[:2]
        rgb = (
            cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            if image.ndim == 2
            else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        )
        pil_img = Image.fromarray(rgb)

        inputs = self._processor(images=pil_img, text=prompt, return_tensors="pt")
        tensor_inputs: dict[str, Any] = {}
        for k, v in inputs.items():
            if hasattr(v, "to"):
                if torch.is_floating_point(v):
                    tensor_inputs[k] = v.to(self._device, dtype=self._dtype)
                else:
                    tensor_inputs[k] = v.to(self._device)
            else:
                tensor_inputs[k] = v

        with torch.inference_mode():
            outputs = self._model(**tensor_inputs)

        # transformers 5.x uses `threshold` (not `box_threshold`) and `text_labels`.
        processed = self._processor.post_process_grounded_object_detection(
            outputs,
            input_ids=tensor_inputs.get("input_ids"),
            threshold=float(box_threshold),
            text_threshold=float(text_threshold),
            target_sizes=[(h, w)],
        )[0]

        scores_t = processed["scores"].float().cpu().tolist()
        boxes_t = processed["boxes"].float().cpu().tolist()
        labels_raw = processed.get("text_labels")
        if labels_raw is None:
            labels_raw = processed.get("labels", [])

        detections: list[dict[str, Any]] = []
        for box, score, label in zip(boxes_t, scores_t, labels_raw, strict=False):
            x0 = max(0.0, min(float(w), float(box[0])))
            y0 = max(0.0, min(float(h), float(box[1])))
            x1 = max(0.0, min(float(w), float(box[2])))
            y1 = max(0.0, min(float(h), float(box[3])))
            if x1 <= x0 or y1 <= y0:
                continue
            detections.append(
                {
                    "bbox_xyxy": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                    "bbox_norm": [
                        round(x0 / w, 6),
                        round(y0 / h, 6),
                        round(x1 / w, 6),
                        round(y1 / h, 6),
                    ],
                    "label": str(label).strip(),
                    "score": round(float(score), 5),
                }
            )

        detections.sort(key=lambda d: (-d["score"], d["bbox_xyxy"]))
        if max_detections > 0:
            detections = detections[: int(max_detections)]

        return {
            "tool": self.tool_name,
            "model_version": self.model_version,
            "image_size": [int(w), int(h)],
            "prompt": prompt,
            "box_threshold": float(box_threshold),
            "text_threshold": float(text_threshold),
            "detections": detections,
        }
