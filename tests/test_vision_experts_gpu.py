"""GPU integration test for Phase 2 local visual experts on RTX 5070 Ti."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_sleuth.core.vram_monitor import reset_peak_vram
from vision_sleuth.models import ExpertPool
from vision_sleuth.tools.cache import canonical_digest

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = REPO_ROOT / "data" / "phase2_samples"


@pytest.mark.gpu
def test_real_visual_experts_cache_and_vram_budget(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    sample_path = SAMPLES_DIR / "small_text_signage.jpg"
    if not sample_path.is_file():
        pytest.skip("Phase 2 sample images not downloaded")

    img = cv2.imread(str(sample_path))
    assert img is not None

    # Create a quick crisp synthetic image with text for deterministic OCR sanity too.
    ocr_img = np.full((180, 520, 3), 255, dtype=np.uint8)
    cv2.putText(ocr_img, "VISION SLEUTH 2026", (24, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3)

    pool = ExpertPool(cache_dir=tmp_path / "gpu_cache", dtype="bfloat16")
    try:
        reset_peak_vram(0)
        d1 = pool.detect(img, "sign. car. building.", box_threshold=0.25, text_threshold=0.25)
        assert d1["_meta"]["cache_tier"] == "miss"
        assert len(d1["detections"]) >= 1

        top_box = d1["detections"][0]["bbox_xyxy"]
        s1 = pool.segment(img, boxes=[top_box])
        assert s1["_meta"]["cache_tier"] == "miss"
        assert s1["segments"][0]["area_px"] > 0

        o1 = pool.ocr(ocr_img, min_score=0.3)
        assert o1["_meta"]["cache_tier"] == "miss"
        assert "VISION" in o1["full_text"].upper() or "SLEUTH" in o1["full_text"].upper()

        peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
        assert peak_gb <= 5.0, f"Peak VRAM exceeded 5.0 GB budget: {peak_gb:.3f} GB"

        # Repeat calls must hit cache 100% and match byte-identically.
        d2 = pool.detect(img, "sign. car. building.", box_threshold=0.25, text_threshold=0.25)
        s2 = pool.segment(img, boxes=[top_box])
        o2 = pool.ocr(ocr_img, min_score=0.3)
        assert d2["_meta"]["cache_tier"] == "l1"
        assert s2["_meta"]["cache_tier"] == "l1"
        assert o2["_meta"]["cache_tier"] == "l1"
        assert canonical_digest(d1["detections"]) == canonical_digest(d2["detections"])
        assert canonical_digest(s1["segments"]) == canonical_digest(s2["segments"])
        assert canonical_digest(o1["items"]) == canonical_digest(o2["items"])
    finally:
        pool.unload()
