"""Promptable instance segmentation via HuggingFace SAM 2.1 (pure PyTorch)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vision_sleuth.core.vram_monitor import clear_cuda_cache
from vision_sleuth.tools.cache import encode_mask

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_MODEL_ID = "facebook/sam2.1-hiera-small"
LOCAL_MODEL_DIR = REPO_ROOT / "models" / "sam2.1-hiera-small"


def _resolve_model_source(model_id: str | Path | None) -> tuple[str, str]:
    if model_id is None:
        if (LOCAL_MODEL_DIR / "model.safetensors").is_file():
            return str(LOCAL_MODEL_DIR), DEFAULT_MODEL_ID
        return DEFAULT_MODEL_ID, DEFAULT_MODEL_ID
    src = str(model_id)
    return src, Path(src).name if Path(src).is_dir() else src


def _mask_geometry(binary_mask: np.ndarray) -> dict[str, Any]:
    h, w = binary_mask.shape[:2]
    ys, xs = np.nonzero(binary_mask)
    area_px = int(xs.size)
    if area_px == 0:
        return {
            "area_px": 0,
            "area_ratio": 0.0,
            "centroid": None,
            "bbox_xyxy": None,
        }
    cx = float(xs.mean())
    cy = float(ys.mean())
    x0, x1 = float(xs.min()), float(xs.max() + 1)
    y0, y1 = float(ys.min()), float(ys.max() + 1)
    return {
        "area_px": area_px,
        "area_ratio": round(float(area_px) / float(h * w), 6),
        "centroid": [round(cx, 2), round(cy, 2)],
        "bbox_xyxy": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
    }


class SAM2Tool:
    """Lazy-loadable pure-PyTorch SAM 2.1 segmentation wrapper."""

    tool_name = "sam2"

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
        from transformers import Sam2Model, Sam2Processor

        dev = (
            self._requested_device
            if self._requested_device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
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

        self._processor = Sam2Processor.from_pretrained(self.model_source)
        self._model = Sam2Model.from_pretrained(
            self.model_source,
            dtype=self._dtype,
        ).to(dev)
        self._model.eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        clear_cuda_cache()

    def segment(
        self,
        image: np.ndarray,
        boxes: Sequence[Sequence[float]] | None = None,
        points: Sequence[Sequence[float]] | None = None,
        point_labels: Sequence[int] | None = None,
        multimask_output: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
            raise ValueError("Expected OpenCV image as 2D or 3D numpy array")
        if not boxes and not points:
            raise ValueError("SAM2Tool.segment requires at least one box or point prompt")

        self.load()

        import torch
        from PIL import Image

        h, w = image.shape[:2]
        rgb = (
            cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            if image.ndim == 2
            else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        )
        pil_img = Image.fromarray(rgb)

        proc_kwargs: dict[str, Any] = {"images": pil_img, "return_tensors": "pt"}
        norm_boxes: list[list[float]] | None = None
        if boxes:
            norm_boxes = [[float(b[0]), float(b[1]), float(b[2]), float(b[3])] for b in boxes]
            proc_kwargs["input_boxes"] = [norm_boxes]
        if points:
            norm_pts = [[float(p[0]), float(p[1])] for p in points]
            labels = (
                [int(lbl) for lbl in point_labels]
                if point_labels is not None
                else [1] * len(norm_pts)
            )
            if len(labels) != len(norm_pts):
                raise ValueError("point_labels length must match points length")
            proc_kwargs["input_points"] = [[norm_pts]]
            proc_kwargs["input_labels"] = [[labels]]

        inputs = self._processor(**proc_kwargs)
        original_sizes = inputs["original_sizes"]
        model_inputs: dict[str, Any] = {}
        for k, v in inputs.items():
            if k == "original_sizes":
                continue
            if hasattr(v, "to"):
                if torch.is_floating_point(v):
                    model_inputs[k] = v.to(self._device, dtype=self._dtype)
                else:
                    model_inputs[k] = v.to(self._device)

        with torch.inference_mode():
            if self._device.startswith("cuda") and self._dtype != torch.float32:
                with torch.autocast(device_type="cuda", dtype=self._dtype):
                    outputs = self._model(**model_inputs, multimask_output=bool(multimask_output))
            else:
                outputs = self._model(**model_inputs, multimask_output=bool(multimask_output))

        # Cast back to float32 CPU before mask post-processing (avoids bfloat16 NumPy issues).
        pred_masks_cpu = outputs.pred_masks.detach().float().cpu()
        iou_scores_cpu = outputs.iou_scores.detach().float().cpu()
        upscaled = self._processor.post_process_masks(
            pred_masks_cpu,
            original_sizes=original_sizes,
        )[0]  # shape: (num_prompts, num_candidates, H, W)
        ious = iou_scores_cpu[0]  # shape: (num_prompts, num_candidates)

        segments: list[dict[str, Any]] = []
        num_prompts = int(upscaled.shape[0])
        for i in range(num_prompts):
            cand_scores = ious[i]
            best_idx = int(torch.argmax(cand_scores).item()) if multimask_output else 0
            best_score = float(cand_scores[best_idx].item())
            binary = (upscaled[i, best_idx].numpy() > 0).astype(np.uint8)
            geom = _mask_geometry(binary)
            prompt_box = norm_boxes[i] if norm_boxes and i < len(norm_boxes) else None
            segments.append(
                {
                    "prompt_index": i,
                    "prompt_box_xyxy": prompt_box,
                    "iou_score": round(best_score, 5),
                    **geom,
                    "mask": encode_mask(binary),
                }
            )

        return {
            "tool": self.tool_name,
            "model_version": self.model_version,
            "image_size": [int(w), int(h)],
            "multimask_output": bool(multimask_output),
            "segments": segments,
        }
