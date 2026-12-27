"""Same-machine benchmark comparing C++20 `_cpp_ops` vs pure Python/NumPy reference."""

from __future__ import annotations

import json
import platform
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from vision_sleuth.ops import (
    HAS_CPP_OPS,
    mask_connected_components,
    nms,
    soft_nms,
    som_greedy_layout,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "benchmarks" / "cpp_ops_bench.json"


def _bench(fn: Callable[[], Any], *, warmup: int, repeats: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return float(np.median(arr)), float(np.mean(arr))


def _random_boxes(rng: np.random.Generator, n: int, width: int = 1024, height: int = 768) -> np.ndarray:
    cx = rng.uniform(0.0, float(width), size=n)
    cy = rng.uniform(0.0, float(height), size=n)
    bw = rng.uniform(12.0, 150.0, size=n)
    bh = rng.uniform(12.0, 150.0, size=n)
    x0 = np.clip(cx - bw * 0.5, 0.0, float(width - 1))
    y0 = np.clip(cy - bh * 0.5, 0.0, float(height - 1))
    x1 = np.clip(cx + bw * 0.5, x0 + 1.0, float(width))
    y1 = np.clip(cy + bh * 0.5, y0 + 1.0, float(height))
    return np.stack([x0, y0, x1, y1], axis=1).astype(np.float64)


def _load_end_to_end_context() -> dict[str, Any]:
    ctx: dict[str, Any] = {}
    tools_path = REPO_ROOT / "benchmarks" / "vision_tools_5070ti.json"
    if tools_path.is_file():
        data = json.loads(tools_path.read_text(encoding="utf-8"))
        lat = data.get("latency_uncached", {})
        ctx["grounding_dino_p50_ms"] = lat.get("grounding_dino", {}).get("p50_ms")
        ctx["sam2_p50_ms"] = lat.get("sam2", {}).get("p50_ms")
        ctx["rapid_ocr_p50_ms"] = lat.get("rapid_ocr", {}).get("p50_ms")
    ablation_path = REPO_ROOT / "benchmarks" / "eval_ablation_matrix.json"
    if ablation_path.is_file():
        data = json.loads(ablation_path.read_text(encoding="utf-8"))
        for row in data.get("comparison_table", []):
            lat_ms = row.get("avg_latency_ms")
            if row.get("tier") == "tier3_full_hybrid" and lat_ms is not None:
                ctx["tier3_v1_avg_latency_s"] = round(float(lat_ms) / 1000.0, 2)
            elif row.get("tier") == "tier3_full_hybrid_v1_1" and lat_ms is not None:
                ctx["tier3_v1_1_avg_latency_s"] = round(float(lat_ms) / 1000.0, 2)
    ctx["note"] = (
        "Single-operator C++20 speedups are large (CPU geometry/layout hotspots), "
        "while their share of GPU expert inference (~58-120 ms) and full cloud-VLM "
        "multi-turn query latency (~12.8-15.3 s) is small. Do not extrapolate single-op "
        "speedups directly to end-to-end VLM latency."
    )
    return ctx


def _record_entry(
    name: str,
    py_fn: Callable[[], Any],
    cpp_fn: Callable[[], Any],
    exact_match: bool,
    *,
    warmup: int = 3,
    repeats: int = 15,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    py_p50, py_mean = _bench(py_fn, warmup=warmup, repeats=repeats)
    cpp_p50, cpp_mean = _bench(cpp_fn, warmup=warmup, repeats=repeats)
    entry: dict[str, Any] = {
        "op": name,
        "python_p50_ms": round(py_p50, 4),
        "python_mean_ms": round(py_mean, 4),
        "cpp_p50_ms": round(cpp_p50, 4),
        "cpp_mean_ms": round(cpp_mean, 4),
        "speedup_p50": round(py_p50 / max(cpp_p50, 1e-9), 2),
        "speedup_mean": round(py_mean / max(cpp_mean, 1e-9), 2),
        "exact_match": bool(exact_match),
        "warmup": warmup,
        "repeats": repeats,
    }
    if extra:
        entry.update(extra)
    return entry


def main() -> int:
    if not HAS_CPP_OPS:
        raise RuntimeError("C++20 _cpp_ops extension is not available. Run scripts/build_cpp.py first.")

    rng = np.random.default_rng(20261227)
    results: list[dict[str, Any]] = []

    # 1. NMS (N=2000, N=5000)
    for n, repeats in ((2000, 15), (5000, 7)):
        boxes = _random_boxes(rng, n, width=1024, height=768)
        scores = rng.uniform(0.05, 1.0, size=n)
        ref = nms(boxes, scores, 0.5, backend="python")
        got = nms(boxes, scores, 0.5, backend="cpp")
        match = bool(np.array_equal(got, ref))
        assert match, f"NMS mismatch for N={n}"
        results.append(
            _record_entry(
                f"nms_{n}",
                lambda b=boxes, s=scores: nms(b, s, 0.5, backend="python"),
                lambda b=boxes, s=scores: nms(b, s, 0.5, backend="cpp"),
                match,
                warmup=2,
                repeats=repeats,
                extra={"n_boxes": n, "kept": int(len(got))},
            )
        )

    # 2. Soft-NMS (Gaussian & Linear, N=1000)
    sboxes = _random_boxes(rng, 1000, width=1024, height=768)
    sscores = rng.uniform(0.05, 1.0, size=1000)
    for method in ("gaussian", "linear"):
        ref_i, ref_s = soft_nms(sboxes, sscores, sigma=0.5, iou_threshold=0.3, score_threshold=0.01, method=method, backend="python")
        got_i, got_s = soft_nms(sboxes, sscores, sigma=0.5, iou_threshold=0.3, score_threshold=0.01, method=method, backend="cpp")
        max_diff = float(np.max(np.abs(got_s - ref_s))) if len(got_s) else 0.0
        match = bool(np.array_equal(got_i, ref_i) and max_diff <= 1e-12)
        assert match, f"Soft-NMS mismatch for {method}: max_diff={max_diff}"
        results.append(
            _record_entry(
                f"soft_nms_{method}_1000",
                lambda b=sboxes, s=sscores, m=method: soft_nms(b, s, sigma=0.5, iou_threshold=0.3, score_threshold=0.01, method=m, backend="python"),
                lambda b=sboxes, s=sscores, m=method: soft_nms(b, s, sigma=0.5, iou_threshold=0.3, score_threshold=0.01, method=m, backend="cpp"),
                match,
                warmup=2,
                repeats=5,
                extra={"n_boxes": 1000, "kept": int(len(got_i)), "max_score_diff": max_diff},
            )
        )

    # 3. SAM2-like mask connected components (1024x1024, 15 blobs + noise)
    h, w = 1024, 1024
    mask = np.zeros((h, w), dtype=np.uint8)
    yy, xx = np.ogrid[:h, :w]
    for _ in range(15):
        cx = int(rng.integers(50, w - 50))
        cy = int(rng.integers(50, h - 50))
        r = int(rng.integers(24, 70))
        mask[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = 1
    for _ in range(120):
        ny = int(rng.integers(0, h - 3))
        nx = int(rng.integers(0, w - 3))
        mask[ny : ny + 2, nx : nx + 2] = 1

    ref_cc = mask_connected_components(mask, min_area=64, connectivity=8, backend="python")
    got_cc = mask_connected_components(mask, min_area=64, connectivity=8, backend="cpp")
    cc_match = (
        bool(np.array_equal(got_cc["filtered_mask"], ref_cc["filtered_mask"]))
        and len(got_cc["components"]) == len(ref_cc["components"])
        and all(
            g["area"] == r["area"]
            and g["bbox"] == r["bbox"]
            and g["perimeter"] == r["perimeter"]
            and abs(g["centroid"][0] - r["centroid"][0]) <= 1e-12
            and abs(g["centroid"][1] - r["centroid"][1]) <= 1e-12
            for g, r in zip(got_cc["components"], ref_cc["components"], strict=True)
        )
    )
    assert cc_match, "mask_connected_components mismatch"
    results.append(
        _record_entry(
            "mask_cc_1024x1024",
            lambda: mask_connected_components(mask, min_area=64, connectivity=8, backend="python"),
            lambda: mask_connected_components(mask, min_area=64, connectivity=8, backend="cpp"),
            cc_match,
            warmup=3,
            repeats=15,
            extra={
                "height": h,
                "width": w,
                "connectivity": 8,
                "min_area": 64,
                "kept_components": len(got_cc["components"]),
                "note": "Python reference uses cv2.connectedComponentsWithStats + vectorized NumPy perimeter.",
            },
        )
    )

    # 4. SoM greedy collision-avoidance layout (N=200, N=500 clustered)
    for n, repeats in ((200, 15), (500, 10)):
        cx = rng.normal(640.0, 90.0, size=n)
        cy = rng.normal(480.0, 70.0, size=n)
        bw = rng.uniform(24.0, 90.0, size=n)
        bh = rng.uniform(24.0, 90.0, size=n)
        lboxes = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1)
        ts = np.stack([rng.integers(20, 38, size=n), rng.integers(18, 28, size=n)], axis=1).astype(np.int32)
        ref_l = som_greedy_layout(lboxes, ts, 1280, 960, backend="python")
        got_l = som_greedy_layout(lboxes, ts, 1280, 960, backend="cpp")
        match = bool(np.array_equal(got_l, ref_l))
        assert match, f"som_greedy_layout mismatch for N={n}"
        results.append(
            _record_entry(
                f"som_layout_{n}",
                lambda b=lboxes, t=ts: som_greedy_layout(b, t, 1280, 960, backend="python"),
                lambda b=lboxes, t=ts: som_greedy_layout(b, t, 1280, 960, backend="cpp"),
                match,
                warmup=2,
                repeats=repeats,
                extra={"n_boxes": n, "image_size": [1280, 960]},
            )
        )

    payload = {
        "schema_version": "1.0",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "compiler": "MSVC 14.44 (Visual Studio 2022 Community, /std:c++20 /O2 /fp:precise)",
        "benchmarks": results,
        "end_to_end_context": _load_end_to_end_context(),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Saved {OUT_PATH.name}:")
    for r in results:
        print(
            f"  {r['op']:24s} | py_p50={r['python_p50_ms']:8.3f} ms | "
            f"cpp_p50={r['cpp_p50_ms']:7.3f} ms | speedup={r['speedup_p50']:6.2f}x | "
            f"exact={r['exact_match']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
