"""Phase 2 benchmark: RTX 5070 Ti local visual experts + SHA256 cache + visual overlays."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from vision_sleuth.core.provenance import CoordinateProvenanceTree  # noqa: E402
from vision_sleuth.core.vram_monitor import get_vram_snapshot, reset_peak_vram  # noqa: E402
from vision_sleuth.models import ExpertPool  # noqa: E402
from vision_sleuth.tools.cache import ToolCache, canonical_digest, decode_mask  # noqa: E402
from vision_sleuth.tools.image_ops import crop_and_zoom  # noqa: E402

SAMPLES_DIR = REPO_ROOT / "data" / "phase2_samples"
OVERLAY_DIR = REPO_ROOT / "docs" / "assets" / "phase2_verification"
CACHE_DIR = REPO_ROOT / ".cache" / "bench_tool_cache"
REPORT_PATH = REPO_ROOT / "benchmarks" / "vision_tools_5070ti.json"

SAMPLE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "filename": "dense_street.jpg",
        "overlay_name": "01_dense_street_overlay.png",
        "prompt": "car. person. traffic light. street sign.",
        "crop_norm": (0.20, 0.25, 0.80, 0.85),
        "box_threshold": 0.28,
        "text_threshold": 0.25,
    },
    {
        "filename": "small_text_signage.jpg",
        "overlay_name": "02_small_text_overlay.png",
        "prompt": "billboard. sign. person. car.",
        "crop_norm": (0.15, 0.15, 0.85, 0.85),
        "box_threshold": 0.25,
        "text_threshold": 0.25,
    },
    {
        "filename": "occluded_objects.jpg",
        "overlay_name": "03_occluded_objects_overlay.png",
        "prompt": "bell pepper. cucumber. cabbage. price tag.",
        "crop_norm": (0.12, 0.20, 0.88, 0.88),
        "box_threshold": 0.25,
        "text_threshold": 0.25,
    },
)

MASK_COLORS: tuple[tuple[int, int, int], ...] = (
    (66, 133, 244),
    (52, 168, 83),
    (251, 188, 5),
    (234, 67, 53),
    (171, 71, 188),
    (0, 172, 193),
)


def _percentiles(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def _render_overlay(
    root_img: np.ndarray,
    crop_bbox_root: tuple[float, float, float, float],
    det_res: dict[str, Any],
    seg_res: dict[str, Any],
    ocr_res: dict[str, Any],
    tree: CoordinateProvenanceTree,
    node_id: str,
    title: str,
) -> np.ndarray:
    canvas = root_img.copy()
    h, w = canvas.shape[:2]

    # 1) Draw nested crop ROI frame
    cx0, cy0, cx1, cy1 = [int(round(v)) for v in crop_bbox_root]
    cv2.rectangle(canvas, (cx0, cy0), (cx1, cy1), (255, 255, 0), 4, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"{title} | ROI node={node_id}",
        (max(12, cx0 + 8), max(36, cy0 + 32)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (0, 0, 0),
        5,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"{title} | ROI node={node_id}",
        (max(12, cx0 + 8), max(36, cy0 + 32)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )

    # 2) Project SAM 2.1 masks onto root image
    mask_layer = canvas.copy()
    for idx, seg in enumerate(seg_res.get("segments", [])[:6]):
        color = MASK_COLORS[idx % len(MASK_COLORS)]
        local_mask = decode_mask(seg["mask"])
        root_mask = tree.project_mask(local_mask, node_id, tree.root_id, threshold=0.5)
        mask_layer[root_mask > 0] = color
        if seg.get("root_centroid") is not None:
            mx, my = [int(round(v)) for v in seg["root_centroid"]]
            cv2.circle(canvas, (mx, my), 7, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (mx, my), 4, color, -1, cv2.LINE_AA)
    canvas = cv2.addWeighted(mask_layer, 0.35, canvas, 0.65, 0.0)

    # 3) Draw GroundingDINO back-projected boxes
    for idx, det in enumerate(det_res.get("detections", [])[:12]):
        x0, y0, x1, y1 = [int(round(v)) for v in det["root_bbox_xyxy"]]
        color = MASK_COLORS[idx % len(MASK_COLORS)]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 3, cv2.LINE_AA)
        label = f"{det['label']} {det['score']:.2f}"
        cv2.putText(
            canvas,
            label,
            (x0, max(22, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            label,
            (x0, max(22, y0 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # 4) Draw RapidOCR back-projected quads & recognized text
    for item in ocr_res.get("items", [])[:18]:
        quad = np.asarray(item["root_quad"], dtype=np.int32)
        cv2.polylines(canvas, [quad], isClosed=True, color=(0, 255, 0), thickness=2, lineType=cv2.LINE_AA)
        tx, ty = int(quad[0, 0]), max(20, int(quad[0, 1]) - 5)
        snippet = item["text"][:28]
        cv2.putText(
            canvas,
            snippet,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            snippet,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    # Scale preview down gently only if massive so PNG artifacts remain crisp and readable
    long_side = max(h, w)
    if long_side > 1800:
        scale = 1800.0 / float(long_side)
        canvas = cv2.resize(canvas, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return canvas


def main() -> int:
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_DIR.exists():
        for f in CACHE_DIR.rglob("*.json"):
            f.unlink(missing_ok=True)

    loaded_samples: list[dict[str, Any]] = []
    for spec in SAMPLE_SPECS:
        path = SAMPLES_DIR / str(spec["filename"])
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Missing or unreadable sample image: {path}")
        h, w = img.shape[:2]
        assert max(h, w) >= 1600, f"Sample {path.name} is not high-res: {w}x{h}"
        loaded_samples.append({**spec, "path": path, "image": img, "width": w, "height": h})

    pool = ExpertPool(cache_dir=CACHE_DIR, dtype="bfloat16")
    base_vram = get_vram_snapshot(0).to_dict()

    # 1) Measure cold load time and incremental VRAM for each model
    cold_load: dict[str, dict[str, Any]] = {}
    for name in ("grounding_dino", "sam2", "rapid_ocr"):
        before = get_vram_snapshot(0)
        t0 = time.perf_counter()
        warmup_ms = pool.warmup(tools=(name,))[name]
        wall_ms = (time.perf_counter() - t0) * 1000.0
        after = get_vram_snapshot(0)
        cold_load[name] = {
            "cold_load_plus_warmup_ms": round(wall_ms, 2),
            "warmup_call_ms": warmup_ms,
            "vram_allocated_after_mb": after.allocated_mb,
            "vram_delta_mb": round(after.allocated_mb - before.allocated_mb, 2),
        }

    # 2) Measure uncached P50/P95 across 10 calls per tool + peak VRAM with all 3 resident
    reset_peak_vram(0)
    dino_latencies: list[float] = []
    sam2_latencies: list[float] = []
    ocr_latencies: list[float] = []

    sample_cases: list[dict[str, Any]] = []
    for s in loaded_samples:
        img = s["image"]
        tree = CoordinateProvenanceTree(s["width"], s["height"])
        crop_res = crop_and_zoom(img, tree, "root", s["crop_norm"], max_side=1024, normalized=True)
        crop_box = crop_res.params["crop"]
        crop_root = (
            float(crop_box["x0"]),
            float(crop_box["y0"]),
            float(crop_box["x1"]),
            float(crop_box["y1"]),
        )
        # First pass generates ground truth cached digest & boxes for SAM2
        det = pool.detect(
            crop_res.image,
            s["prompt"],
            box_threshold=float(s["box_threshold"]),
            text_threshold=float(s["text_threshold"]),
            use_cache=False,
            tree=tree,
            node_id=crop_res.node_id,
        )
        top_boxes = [d["bbox_xyxy"] for d in det["detections"][:4]]
        if not top_boxes:
            cw, ch = crop_res.width, crop_res.height
            top_boxes = [[cw * 0.2, ch * 0.2, cw * 0.8, ch * 0.8]]
        seg = pool.segment(
            crop_res.image,
            boxes=top_boxes,
            use_cache=False,
            tree=tree,
            node_id=crop_res.node_id,
        )
        ocr = pool.ocr(
            crop_res.image,
            min_score=0.3,
            use_cache=False,
            tree=tree,
            node_id=crop_res.node_id,
        )
        overlay = _render_overlay(
            img,
            crop_root,
            det,
            seg,
            ocr,
            tree,
            crop_res.node_id,
            s["filename"],
        )
        overlay_path = OVERLAY_DIR / str(s["overlay_name"])
        assert cv2.imwrite(str(overlay_path), overlay)

        sample_cases.append(
            {
                "spec": s,
                "crop_img": crop_res.image,
                "top_boxes": top_boxes,
                "overlay_rel": overlay_path.relative_to(REPO_ROOT).as_posix(),
                "det_count": len(det["detections"]),
                "seg_count": len(seg["segments"]),
                "ocr_count": len(ocr["items"]),
                "ocr_preview": [it["text"] for it in ocr["items"][:6]],
            }
        )

    # Timed 10 uncached inferences per tool across the 3 cropped high-res ROIs
    uncached_digests: dict[str, dict[int, str]] = {"grounding_dino": {}, "sam2": {}, "rapid_ocr": {}}
    pool.cache.clear()
    for i in range(10):
        sc = sample_cases[i % len(sample_cases)]
        s = sc["spec"]
        d = pool.detect(
            sc["crop_img"],
            s["prompt"],
            box_threshold=float(s["box_threshold"]),
            text_threshold=float(s["text_threshold"]),
            use_cache=(i < 3),  # populate cache once per unique image while timing real inference
        )
        dino_latencies.append(float(d["_meta"]["latency_ms"]))
        if i < 3:
            uncached_digests["grounding_dino"][i] = canonical_digest(d["detections"])

        sg = pool.segment(sc["crop_img"], boxes=sc["top_boxes"], use_cache=(i < 3))
        sam2_latencies.append(float(sg["_meta"]["latency_ms"]))
        if i < 3:
            uncached_digests["sam2"][i] = canonical_digest(sg["segments"])

        oc = pool.ocr(sc["crop_img"], min_score=0.3, use_cache=(i < 3))
        ocr_latencies.append(float(oc["_meta"]["latency_ms"]))
        if i < 3:
            uncached_digests["rapid_ocr"][i] = canonical_digest(oc["items"])

    resident_vram = get_vram_snapshot(0).to_dict()
    assert resident_vram["max_allocated_mb"] / 1024.0 <= 5.0, (
        f"Peak VRAM exceeded 5.0 GB budget: {resident_vram['max_allocated_mb']} MB"
    )

    # 3) Measure L1 memory cache hits + byte-level SHA256 equality
    pool.cache.reset_stats()
    l1_lat: dict[str, list[float]] = {"grounding_dino": [], "sam2": [], "rapid_ocr": []}
    byte_equal_l1 = True
    for i in range(3):
        sc = sample_cases[i]
        s = sc["spec"]
        d = pool.detect(
            sc["crop_img"],
            s["prompt"],
            box_threshold=float(s["box_threshold"]),
            text_threshold=float(s["text_threshold"]),
            use_cache=True,
        )
        assert d["_meta"]["cache_tier"] == "l1"
        l1_lat["grounding_dino"].append(float(d["_meta"]["latency_ms"]))
        byte_equal_l1 = byte_equal_l1 and (
            canonical_digest(d["detections"]) == uncached_digests["grounding_dino"][i]
        )

        sg = pool.segment(sc["crop_img"], boxes=sc["top_boxes"], use_cache=True)
        assert sg["_meta"]["cache_tier"] == "l1"
        l1_lat["sam2"].append(float(sg["_meta"]["latency_ms"]))
        byte_equal_l1 = byte_equal_l1 and (
            canonical_digest(sg["segments"]) == uncached_digests["sam2"][i]
        )

        oc = pool.ocr(sc["crop_img"], min_score=0.3, use_cache=True)
        assert oc["_meta"]["cache_tier"] == "l1"
        l1_lat["rapid_ocr"].append(float(oc["_meta"]["latency_ms"]))
        byte_equal_l1 = byte_equal_l1 and (
            canonical_digest(oc["items"]) == uncached_digests["rapid_ocr"][i]
        )
    l1_stats = pool.cache.stats()

    # 4) Measure L2 disk cache hits via a brand-new ToolCache instance + byte-level equality
    fresh_pool = ExpertPool(cache=ToolCache(cache_dir=CACHE_DIR))
    l2_lat: dict[str, list[float]] = {"grounding_dino": [], "sam2": [], "rapid_ocr": []}
    byte_equal_l2 = True
    for i in range(3):
        sc = sample_cases[i]
        s = sc["spec"]
        d = fresh_pool.detect(
            sc["crop_img"],
            s["prompt"],
            box_threshold=float(s["box_threshold"]),
            text_threshold=float(s["text_threshold"]),
            use_cache=True,
        )
        assert d["_meta"]["cache_tier"] == "l2"
        l2_lat["grounding_dino"].append(float(d["_meta"]["latency_ms"]))
        byte_equal_l2 = byte_equal_l2 and (
            canonical_digest(d["detections"]) == uncached_digests["grounding_dino"][i]
        )

        sg = fresh_pool.segment(sc["crop_img"], boxes=sc["top_boxes"], use_cache=True)
        assert sg["_meta"]["cache_tier"] == "l2"
        l2_lat["sam2"].append(float(sg["_meta"]["latency_ms"]))
        byte_equal_l2 = byte_equal_l2 and (
            canonical_digest(sg["segments"]) == uncached_digests["sam2"][i]
        )

        oc = fresh_pool.ocr(sc["crop_img"], min_score=0.3, use_cache=True)
        assert oc["_meta"]["cache_tier"] == "l2"
        l2_lat["rapid_ocr"].append(float(oc["_meta"]["latency_ms"]))
        byte_equal_l2 = byte_equal_l2 and (
            canonical_digest(oc["items"]) == uncached_digests["rapid_ocr"][i]
        )
    l2_stats = fresh_pool.cache.stats()
    assert byte_equal_l1 and byte_equal_l2, "Cache digest mismatch detected!"

    # 5) Unload and measure post-unload VRAM
    post_unload_vram = pool.unload()

    report = {
        "hardware": {
            "device_name": resident_vram["device_name"],
            "total_vram_mb": resident_vram["total_mb"],
            "dtype": "bfloat16",
            "baseline_vram_mb": base_vram["allocated_mb"],
            "resident_allocated_mb": resident_vram["allocated_mb"],
            "resident_reserved_mb": resident_vram["reserved_mb"],
            "peak_allocated_mb": resident_vram["max_allocated_mb"],
            "peak_allocated_gb": round(resident_vram["max_allocated_mb"] / 1024.0, 4),
            "post_unload_allocated_mb": post_unload_vram["allocated_mb"],
            "target_3_5gb_met": (resident_vram["max_allocated_mb"] / 1024.0) <= 3.5,
            "limit_5_0gb_met": (resident_vram["max_allocated_mb"] / 1024.0) <= 5.0,
        },
        "cold_load": cold_load,
        "latency_uncached": {
            "grounding_dino": _percentiles(dino_latencies),
            "sam2": _percentiles(sam2_latencies),
            "rapid_ocr": _percentiles(ocr_latencies),
        },
        "cache_verification": {
            "l1_hit_rate": l1_stats["hit_rate"],
            "l2_hit_rate": l2_stats["hit_rate"],
            "byte_equal_l1": byte_equal_l1,
            "byte_equal_l2": byte_equal_l2,
            "l1_latency": {k: _percentiles(v) for k, v in l1_lat.items()},
            "l2_latency": {k: _percentiles(v) for k, v in l2_lat.items()},
            "l1_speedup_p50": {
                "grounding_dino": round(
                    _percentiles(dino_latencies)["p50_ms"] / max(0.01, _percentiles(l1_lat["grounding_dino"])["p50_ms"]),
                    2,
                ),
                "sam2": round(
                    _percentiles(sam2_latencies)["p50_ms"] / max(0.01, _percentiles(l1_lat["sam2"])["p50_ms"]),
                    2,
                ),
                "rapid_ocr": round(
                    _percentiles(ocr_latencies)["p50_ms"] / max(0.01, _percentiles(l1_lat["rapid_ocr"])["p50_ms"]),
                    2,
                ),
            },
            "l2_speedup_p50": {
                "grounding_dino": round(
                    _percentiles(dino_latencies)["p50_ms"] / max(0.01, _percentiles(l2_lat["grounding_dino"])["p50_ms"]),
                    2,
                ),
                "sam2": round(
                    _percentiles(sam2_latencies)["p50_ms"] / max(0.01, _percentiles(l2_lat["sam2"])["p50_ms"]),
                    2,
                ),
                "rapid_ocr": round(
                    _percentiles(ocr_latencies)["p50_ms"] / max(0.01, _percentiles(l2_lat["rapid_ocr"])["p50_ms"]),
                    2,
                ),
            },
        },
        "samples": [
            {
                "filename": sc["spec"]["filename"],
                "size": [sc["spec"]["width"], sc["spec"]["height"]],
                "prompt": sc["spec"]["prompt"],
                "det_count": sc["det_count"],
                "seg_count": sc["seg_count"],
                "ocr_count": sc["ocr_count"],
                "ocr_preview": sc["ocr_preview"],
                "overlay_path": sc["overlay_rel"],
            }
            for sc in sample_cases
        ],
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
