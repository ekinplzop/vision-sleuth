"""Resumable benchmark evaluation CLI for VisionSleuth (Phase 4 & Phase 5)."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vision_sleuth.agent.prompts import get_system_prompt, get_tool_schemas  # noqa: E402
from vision_sleuth.agent.state_machine import VisionSleuthAgent  # noqa: E402
from vision_sleuth.agent.trace import AgentBudget, AgentMode, TraceRecord  # noqa: E402
from vision_sleuth.core.config import FoveatedConfig, VisionSleuthConfig  # noqa: E402
from vision_sleuth.eval.loaders import (  # noqa: E402
    EvalItem,
    assert_no_prompt_leakage,
    compute_file_sha256,
    load_manifest,
)
from vision_sleuth.eval.scorers import score_item  # noqa: E402
from vision_sleuth.models import ExpertPool  # noqa: E402
from vision_sleuth.providers import create_provider, load_env_file  # noqa: E402

PURE_FORMAT_SUFFIX = {
    "mcq": "\nRespond with only the single option letter (A, B, C, or D).",
    "numeric": "\nRespond with only the final integer count.",
    "exact": "\nRespond concisely with only the exact text written in the image.",
    "open": "",
}


def _tier_settings(tier: str) -> tuple[AgentMode, int, int, int]:
    """Return `(mode, overview_max_side, zoom_max_side, max_steps)` for a tier."""
    if tier == "tier1_pure_768":
        return AgentMode.PURE, 768, 768, 2
    if tier == "tier1_pure_fullres":
        return AgentMode.PURE, 4096, 4096, 2
    if tier == "tier2_crop_only":
        return AgentMode.CROP_ONLY, 768, 1024, 6
    if tier.startswith("tier3_full_hybrid"):
        return AgentMode.FULL, 768, 1024, 8
    if tier.startswith("tier4_local_only"):
        return AgentMode.FULL, 768, 1024, 8
    raise ValueError(f"Unsupported tier: {tier}")


class _LockedExpertPool:
    """Thread-safe proxy serializing only GPU expert calls while overlapping cloud HTTP turns."""

    def __init__(self, pool: ExpertPool) -> None:
        self._pool = pool
        self._lock = threading.Lock()

    def detect(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            return self._pool.detect(*args, **kwargs)

    def segment(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            return self._pool.segment(*args, **kwargs)

    def ocr(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            return self._pool.ocr(*args, **kwargs)

    def warmup(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        with self._lock:
            return self._pool.warmup(*args, **kwargs)

    def unload(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            return self._pool.unload(*args, **kwargs)


def _build_query(item: EvalItem, mode: AgentMode) -> str:
    # Keep question verbatim with zero answer leakage; add only neutral output-format instruction.
    if mode == AgentMode.PURE:
        return item.question.strip() + PURE_FORMAT_SUFFIX.get(item.answer_type, "")
    return item.question.strip() + PURE_FORMAT_SUFFIX.get(item.answer_type, "")


def _eval_one_item(
    item: EvalItem,
    benchmark: str,
    tier: str,
    trace_subdir: str,
    provider_name: str,
    model_name: str,
    base_url: str | None,
    traces_dir: Path,
    resume: bool,
    expert_pool: Any | None,
    max_usd_per_item: float,
    image_format: str,
    shared_provider: Any | None = None,
    provider_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    mode, ov_max, zoom_max, max_steps = _tier_settings(tier)
    trace_path = traces_dir / trace_subdir / benchmark / f"{item.item_id}.json"
    try:
        trace_rel = trace_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        trace_rel = trace_path.as_posix()

    if resume and trace_path.is_file():
        try:
            tr = TraceRecord.load_json(trace_path)
            if tr.stop_reason != "error" and tr.final_answer.strip():
                sr = score_item(item, tr.final_answer)
                return {
                    "item_id": item.item_id,
                    "benchmark": benchmark,
                    "tier": tier,
                    "correct": sr.correct,
                    "score": sr.score,
                    "method": sr.method,
                    "prediction": tr.final_answer,
                    "reference": item.answer,
                    "stop_reason": tr.stop_reason,
                    "tools_used": [te.tool_name for st in tr.steps for te in st.tool_executions],
                    "steps": tr.total_steps,
                    "prompt_tokens": tr.total_prompt_tokens,
                    "image_tokens": tr.total_image_tokens,
                    "completion_tokens": tr.total_completion_tokens,
                    "estimated_usd": tr.total_estimated_usd,
                    "latency_ms": tr.total_latency_ms,
                    "citations": len(tr.citations),
                    "error": None,
                    "trace_relpath": trace_rel,
                    "resumed": True,
                }
        except Exception:  # noqa: BLE001
            pass

    if not item.image_path:
        raise FileNotFoundError(f"Manifest item {item.item_id} missing image_path")
    img_path = Path(item.image_path)
    if not img_path.is_absolute():
        img_path = REPO_ROOT / img_path
    if not img_path.is_file():
        raise FileNotFoundError(f"Image file missing: {img_path}")

    query = _build_query(item, mode)
    assert_no_prompt_leakage(query, item)
    tool_descs = [t["function"]["description"] for t in get_tool_schemas(mode)]
    assert_no_prompt_leakage(get_system_prompt(mode), item, tool_descriptions=tool_descs)

    owns_provider = shared_provider is None
    provider = (
        shared_provider
        if shared_provider is not None
        else create_provider(
            provider=provider_name,
            model=model_name,
            base_url=base_url,
            timeout_s=90.0,
        )
    )
    t0 = time.perf_counter()
    try:
        config = VisionSleuthConfig(
            foveated=FoveatedConfig(overview_max_side=ov_max, zoom_max_side=zoom_max)
        )
        budget = AgentBudget(
            max_steps=max_steps,
            max_usd=max_usd_per_item,
            max_wall_time_s=150.0,
        )
        agent = VisionSleuthAgent(
            provider=provider,
            mode=mode,
            budget=budget,
            config=config,
            expert_pool=expert_pool,
            image_format=image_format,
        )
        if provider_lock is not None:
            with provider_lock:
                trace = agent.run(image=img_path, query=query, trace_out=trace_path)
        else:
            trace = agent.run(image=img_path, query=query, trace_out=trace_path)

        sr = score_item(item, trace.final_answer)
        return {
            "item_id": item.item_id,
            "benchmark": benchmark,
            "tier": tier,
            "correct": sr.correct,
            "score": sr.score,
            "method": sr.method,
            "prediction": trace.final_answer,
            "reference": item.answer,
            "stop_reason": trace.stop_reason,
            "tools_used": [te.tool_name for st in trace.steps for te in st.tool_executions],
            "steps": trace.total_steps,
            "prompt_tokens": trace.total_prompt_tokens,
            "image_tokens": trace.total_image_tokens,
            "completion_tokens": trace.total_completion_tokens,
            "estimated_usd": trace.total_estimated_usd,
            "latency_ms": trace.total_latency_ms or (time.perf_counter() - t0) * 1000.0,
            "citations": len(trace.citations),
            "error": None,
            "trace_relpath": trace_rel,
            "resumed": False,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "item_id": item.item_id,
            "benchmark": benchmark,
            "tier": tier,
            "correct": False,
            "score": 0.0,
            "method": item.answer_type,
            "prediction": "",
            "reference": item.answer,
            "stop_reason": "error",
            "steps": 0,
            "prompt_tokens": 0,
            "image_tokens": 0,
            "completion_tokens": 0,
            "estimated_usd": 0.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "citations": 0,
            "error": str(exc)[:300],
            "trace_relpath": trace_rel,
            "resumed": False,
        }
    finally:
        if owns_provider:
            provider.close()


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "total": 0,
            "correct": 0,
            "accuracy": 0.0,
            "errors": 0,
            "avg_steps": 0.0,
            "avg_latency_ms": 0.0,
            "avg_prompt_tokens": 0.0,
            "avg_image_tokens": 0.0,
            "avg_completion_tokens": 0.0,
            "avg_usd": 0.0,
            "total_usd": 0.0,
            "avg_citations": 0.0,
        }
    correct = sum(1 for r in rows if r["correct"])
    errors = sum(1 for r in rows if r["error"])
    total_usd = sum(float(r["estimated_usd"]) for r in rows)
    return {
        "total": n,
        "correct": correct,
        "accuracy": round(correct / n, 6),
        "errors": errors,
        "avg_steps": round(sum(r["steps"] for r in rows) / n, 3),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 2),
        "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / n, 2),
        "avg_image_tokens": round(sum(r["image_tokens"] for r in rows) / n, 2),
        "avg_completion_tokens": round(sum(r["completion_tokens"] for r in rows) / n, 2),
        "avg_usd": round(total_usd / n, 6),
        "total_usd": round(total_usd, 6),
        "avg_citations": round(sum(r["citations"] for r in rows) / n, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run VisionSleuth benchmark evaluation.")
    parser.add_argument("--benchmarks", default="vstar_bench,countbench,hr_bench")
    parser.add_argument("--tiers", default="tier1_pure_768,tier1_pure_fullres")
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-usd-per-item", type=float, default=0.35)
    parser.add_argument("--image-format", choices=("jpeg", "png"), default="jpeg")
    parser.add_argument("--traces-dir", type=Path, default=REPO_ROOT / "traces" / "eval")
    parser.add_argument("--traces-subdir", default=None, help="Optional override subdir name per tier.")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "benchmarks" / "eval_baseline.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args(argv)

    load_env_file(args.env_file)
    bench_names = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    tier_names = [t.strip() for t in args.tiers.split(",") if t.strip()]

    manifests_meta: dict[str, dict[str, Any]] = {}
    bench_items: dict[str, list[EvalItem]] = {}
    for bname in bench_names:
        mp = REPO_ROOT / "benchmarks" / "manifests" / f"{bname}.jsonl"
        sp = REPO_ROOT / "benchmarks" / "manifests" / f"{bname}.sha256"
        items = load_manifest(mp, sp)
        if args.limit is not None:
            items = items[: args.limit]
        bench_items[bname] = items
        manifests_meta[bname] = {
            "manifest_path": f"benchmarks/manifests/{bname}.jsonl",
            "manifest_sha256": compute_file_sha256(mp),
            "num_items": len(items),
        }

    report: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "provider": args.provider,
        "model": args.model,
        "image_format": args.image_format,
        "manifests": manifests_meta,
        "tiers": {},
    }

    for tier in tier_names:
        mode, ov_max, zoom_max, max_steps = _tier_settings(tier)
        trace_subdir = args.traces_subdir if (args.traces_subdir and len(tier_names) == 1) else tier
        raw_pool: ExpertPool | None = None
        locked_pool: _LockedExpertPool | None = None
        shared_provider: Any | None = None
        provider_lock: threading.Lock | None = None
        is_local_vlm = args.provider.strip().lower() in {"local_qwen_vl", "qwen_local"}
        effective_workers = 1 if is_local_vlm else max(1, int(args.workers))
        if mode == AgentMode.FULL:
            raw_pool = ExpertPool(cache_dir=REPO_ROOT / ".cache" / "eval_tool_cache", dtype="bfloat16")
            raw_pool.warmup()
            locked_pool = _LockedExpertPool(raw_pool)
        if is_local_vlm:
            shared_provider = create_provider(
                provider=args.provider,
                model=args.model,
                base_url=args.base_url,
            )
            provider_lock = threading.Lock()

        tier_results: dict[str, Any] = {
            "mode": mode.value,
            "overview_max_side": ov_max,
            "zoom_max_side": zoom_max,
            "max_steps": max_steps,
            "trace_subdir": trace_subdir,
            "benchmarks": {},
        }
        all_rows: list[dict[str, Any]] = []
        try:
            for bname in bench_names:
                items = bench_items[bname]
                print(
                    f"\n=== [{tier}] {bname} ({len(items)} items, workers={effective_workers}) ===",
                    flush=True,
                )
                rows: list[dict[str, Any]] = []
                t_start = time.perf_counter()
                with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                    futs = [
                        pool.submit(
                            _eval_one_item,
                            it,
                            bname,
                            tier,
                            trace_subdir,
                            args.provider,
                            args.model,
                            args.base_url,
                            args.traces_dir,
                            args.resume,
                            locked_pool,
                            args.max_usd_per_item,
                            args.image_format,
                            shared_provider,
                            provider_lock,
                        )
                        for it in items
                    ]
                    for done, fut in enumerate(as_completed(futs), start=1):
                        row = fut.result()
                        rows.append(row)
                        if done % 25 == 0 or done == len(items):
                            cur_ok = sum(1 for r in rows if r["correct"])
                            cur_err = sum(1 for r in rows if r["error"])
                            elapsed = time.perf_counter() - t_start
                            print(
                                f"  [{tier}/{bname}] {done}/{len(items)} "
                                f"acc={cur_ok / done:.3f} errors={cur_err} elapsed={elapsed:.1f}s",
                                flush=True,
                            )
                rows.sort(key=lambda r: r["item_id"])
                summary = _summarize_rows(rows)
                tier_results["benchmarks"][bname] = {
                    **summary,
                    "per_item_index": [
                        {
                            "item_id": r["item_id"],
                            "correct": r["correct"],
                            "score": r["score"],
                            "prediction": r["prediction"],
                            "reference": r["reference"],
                            "steps": r["steps"],
                            "latency_ms": r["latency_ms"],
                            "estimated_usd": r["estimated_usd"],
                            "error": r["error"],
                            "trace_relpath": r["trace_relpath"],
                        }
                        for r in rows
                    ],
                }
                all_rows.extend(rows)
                print(f"  DONE {tier}/{bname}: {json.dumps(summary)}", flush=True)
        finally:
            if raw_pool is not None:
                raw_pool.unload()
            if shared_provider is not None:
                shared_provider.close()

        tier_results["overall_micro"] = _summarize_rows(all_rows)
        macro_acc = (
            sum(tier_results["benchmarks"][b]["accuracy"] for b in bench_names) / len(bench_names)
            if bench_names
            else 0.0
        )
        tier_results["overall_macro_accuracy"] = round(macro_acc, 6)
        report["tiers"][tier] = tier_results

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n=== SAVED {args.output.as_posix()} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
