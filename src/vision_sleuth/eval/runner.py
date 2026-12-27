"""Unified 4-tier ablation matrix runner and trace aggregator."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from vision_sleuth.eval.loaders import (
    EvalItem,
    assert_no_prompt_leakage,
    load_manifest,
    verify_manifest_sha256,
)
from vision_sleuth.eval.scorers import LLMJudgeScorer, ScoreResult, score_item

ABLATION_TIERS: tuple[str, ...] = (
    "tier1_pure_768",
    "tier1_pure_fullres",
    "tier2_crop_only",
    "tier3_full_hybrid",
    "tier4_local_only",
)

TierName = Literal[
    "tier1_pure_768",
    "tier1_pure_fullres",
    "tier2_crop_only",
    "tier3_full_hybrid",
    "tier4_local_only",
]


class SolverOutput(BaseModel):
    """Normalized output returned by a pluggable tier solver."""

    prediction: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    image_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    estimated_usd: float = Field(default=0.0, ge=0.0)
    steps: int = Field(default=1, ge=0)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None
    model: str | None = None
    provider: str | None = None
    trace: dict[str, Any] = Field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        input_tokens = self.prompt_tokens if self.prompt_tokens > 0 else self.image_tokens
        return input_tokens + self.completion_tokens


SolverFn = Callable[[EvalItem, str], SolverOutput]


class ItemTraceRecord(BaseModel):
    """Complete per-question trace persisted for auditing and bad-case analysis."""

    item_id: str
    dataset: str
    tier: str
    category: str | None = None
    question: str
    answer_type: str
    reference: str
    prediction: str
    correct: bool
    score: float = Field(ge=0.0, le=1.0)
    method: str
    latency_ms: float
    prompt_tokens: int
    image_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_usd: float
    steps: int
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None
    model: str | None = None
    provider: str | None = None
    score_detail: ScoreResult
    trace: dict[str, Any] = Field(default_factory=dict)
    timestamp_utc: str


class TierSummary(BaseModel):
    """Aggregated summary JSON for one ablation tier on a locked manifest."""

    schema_version: str = "1.0"
    tier: str
    dataset: str
    manifest_path: str
    manifest_sha256: str
    num_items: int
    num_correct: int
    accuracy: float
    avg_latency_ms: float
    avg_tokens: float
    avg_steps: float
    avg_usd: float
    total_usd: float
    error_count: int
    judge_model: str | None = None
    judge_prompt_sha256: str | None = None
    timestamp_utc: str
    trace_dir: str
    per_item_index: list[dict[str, Any]]


class AblationMatrixReport(BaseModel):
    """Cross-tier ablation comparison report on a single locked manifest."""

    schema_version: str = "1.0"
    dataset: str
    manifest_sha256: str
    judge_model: str | None = None
    judge_prompt_sha256: str | None = None
    timestamp_utc: str
    tiers: dict[str, TierSummary]
    comparison_table: list[dict[str, Any]]


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _safe_filename(item_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.\-]", "_", item_id).strip("_")
    return cleaned or "item"


def _write_json(path: Path, payload: BaseModel | dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _build_comparison_table(tiers: dict[str, TierSummary]) -> list[dict[str, Any]]:
    ordered_names = [t for t in ABLATION_TIERS if t in tiers]
    ordered_names.extend(sorted(t for t in tiers if t not in ABLATION_TIERS))
    baseline = tiers.get("tier1_pure_768") or (tiers[ordered_names[0]] if ordered_names else None)
    base_acc = baseline.accuracy if baseline is not None else 0.0

    rows: list[dict[str, Any]] = []
    for name in ordered_names:
        summary = tiers[name]
        rows.append(
            {
                "tier": name,
                "num_items": summary.num_items,
                "num_correct": summary.num_correct,
                "accuracy": summary.accuracy,
                "delta_accuracy": round(summary.accuracy - base_acc, 6),
                "avg_latency_ms": summary.avg_latency_ms,
                "avg_tokens": summary.avg_tokens,
                "avg_steps": summary.avg_steps,
                "avg_usd": summary.avg_usd,
                "total_usd": summary.total_usd,
                "error_count": summary.error_count,
            }
        )
    return rows


def run_tier(
    items: Sequence[EvalItem],
    tier: str,
    solver_fn: SolverFn,
    output_dir: str | Path,
    *,
    manifest_path: str | Path = "",
    manifest_sha256: str = "",
    judge: LLMJudgeScorer | None = None,
    dataset: str | None = None,
    system_prompt: str | None = None,
    tool_descriptions: Sequence[str] | None = None,
    use_judge_fallback: bool = False,
) -> TierSummary:
    """Run a single evaluation tier over items, saving per-item traces and summary JSON."""
    out_root = Path(output_dir) / tier
    trace_dir = out_root / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    dataset_name = dataset or (items[0].dataset if items else "unknown")
    per_item_index: list[dict[str, Any]] = []
    total_correct = 0
    total_latency_ms = 0.0
    total_tokens = 0
    total_steps = 0
    total_usd = 0.0
    error_count = 0

    for item in items:
        if system_prompt is not None:
            assert_no_prompt_leakage(
                system_prompt,
                item,
                tool_descriptions=tool_descriptions,
            )

        solver_out = solver_fn(item, tier)
        if not isinstance(solver_out, SolverOutput):
            solver_out = SolverOutput.model_validate(solver_out)

        sres = score_item(
            item,
            solver_out.prediction,
            judge=judge,
            use_judge_fallback=use_judge_fallback,
        )

        if sres.correct:
            total_correct += 1
        if solver_out.error:
            error_count += 1

        total_latency_ms += solver_out.latency_ms
        total_tokens += solver_out.total_tokens
        total_steps += solver_out.steps
        total_usd += solver_out.estimated_usd

        trace_filename = f"{_safe_filename(item.item_id)}.json"
        trace_path = trace_dir / trace_filename
        record = ItemTraceRecord(
            item_id=item.item_id,
            dataset=item.dataset,
            tier=tier,
            category=item.category,
            question=item.question,
            answer_type=item.answer_type,
            reference=item.answer,
            prediction=solver_out.prediction,
            correct=sres.correct,
            score=sres.score,
            method=sres.method,
            latency_ms=solver_out.latency_ms,
            prompt_tokens=solver_out.prompt_tokens,
            image_tokens=solver_out.image_tokens,
            completion_tokens=solver_out.completion_tokens,
            total_tokens=solver_out.total_tokens,
            estimated_usd=solver_out.estimated_usd,
            steps=solver_out.steps,
            tool_calls=solver_out.tool_calls,
            error=solver_out.error,
            model=solver_out.model,
            provider=solver_out.provider,
            score_detail=sres,
            trace=solver_out.trace,
            timestamp_utc=_utc_now_iso(),
        )
        _write_json(trace_path, record)

        per_item_index.append(
            {
                "item_id": item.item_id,
                "correct": sres.correct,
                "score": sres.score,
                "method": sres.method,
                "category": item.category,
                "latency_ms": round(solver_out.latency_ms, 3),
                "tokens": solver_out.total_tokens,
                "usd": round(solver_out.estimated_usd, 8),
                "steps": solver_out.steps,
                "error": solver_out.error,
                "trace_file": f"traces/{trace_filename}",
            }
        )

    n = len(items)
    summary = TierSummary(
        tier=tier,
        dataset=dataset_name,
        manifest_path=str(manifest_path),
        manifest_sha256=manifest_sha256,
        num_items=n,
        num_correct=total_correct,
        accuracy=round(total_correct / n, 6) if n else 0.0,
        avg_latency_ms=round(total_latency_ms / n, 3) if n else 0.0,
        avg_tokens=round(total_tokens / n, 3) if n else 0.0,
        avg_steps=round(total_steps / n, 3) if n else 0.0,
        avg_usd=round(total_usd / n, 8) if n else 0.0,
        total_usd=round(total_usd, 8),
        error_count=error_count,
        judge_model=judge.judge_model if judge is not None else None,
        judge_prompt_sha256=judge.judge_prompt_sha256 if judge is not None else None,
        timestamp_utc=_utc_now_iso(),
        trace_dir=str(trace_dir.as_posix()),
        per_item_index=per_item_index,
    )
    _write_json(out_root / "summary.json", summary)
    return summary


def aggregate_tier_reports(
    report_paths: Sequence[str | Path],
    output_path: str | Path | None = None,
    *,
    require_same_manifest: bool = True,
) -> AblationMatrixReport:
    """Aggregate multiple TierSummary JSON files into an AblationMatrixReport."""
    if not report_paths:
        raise ValueError("At least one tier summary report path is required")

    tiers: dict[str, TierSummary] = {}
    for raw_path in report_paths:
        path = Path(raw_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        summary = TierSummary.model_validate(payload)
        if summary.tier in tiers:
            raise ValueError(f"Duplicate tier summary found: {summary.tier!r}")
        tiers[summary.tier] = summary

    manifests = {s.manifest_sha256 for s in tiers.values()}
    if require_same_manifest and len(manifests) > 1:
        raise ValueError(
            f"Refusing to aggregate mismatched manifests across tiers: {sorted(manifests)}"
        )

    datasets = {s.dataset for s in tiers.values()}
    dataset_name = next(iter(datasets)) if len(datasets) == 1 else "mixed"
    first = next(iter(tiers.values()))
    judge_models = {s.judge_model for s in tiers.values() if s.judge_model}
    judge_hashes = {s.judge_prompt_sha256 for s in tiers.values() if s.judge_prompt_sha256}

    report = AblationMatrixReport(
        dataset=dataset_name,
        manifest_sha256=first.manifest_sha256,
        judge_model=next(iter(judge_models)) if len(judge_models) == 1 else None,
        judge_prompt_sha256=next(iter(judge_hashes)) if len(judge_hashes) == 1 else None,
        timestamp_utc=_utc_now_iso(),
        tiers=tiers,
        comparison_table=_build_comparison_table(tiers),
    )
    if output_path is not None:
        _write_json(Path(output_path), report)
    return report


def run_ablation_matrix(
    manifest_path: str | Path,
    solver_fn: SolverFn,
    output_dir: str | Path,
    *,
    tiers: Sequence[str] = ABLATION_TIERS,
    sha256_path: str | Path | None = None,
    judge: LLMJudgeScorer | None = None,
    system_prompt: str | None = None,
    tool_descriptions: Sequence[str] | None = None,
    write_matrix_path: str | Path | None = None,
    use_judge_fallback: bool = False,
) -> AblationMatrixReport:
    """Verify a manifest, execute all ablation tiers, and emit eval_ablation_matrix.json."""
    manifest = Path(manifest_path)
    manifest_sha256 = verify_manifest_sha256(manifest, sha256_path)
    items = load_manifest(manifest, sha256_path)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tier_summaries: dict[str, TierSummary] = {}
    for tier in tiers:
        summary = run_tier(
            items=items,
            tier=tier,
            solver_fn=solver_fn,
            output_dir=out_dir,
            manifest_path=manifest.as_posix(),
            manifest_sha256=manifest_sha256,
            judge=judge,
            dataset=items[0].dataset if items else manifest.stem,
            system_prompt=system_prompt,
            tool_descriptions=tool_descriptions,
            use_judge_fallback=use_judge_fallback,
        )
        tier_summaries[tier] = summary

    matrix = AblationMatrixReport(
        dataset=items[0].dataset if items else manifest.stem,
        manifest_sha256=manifest_sha256,
        judge_model=judge.judge_model if judge is not None else None,
        judge_prompt_sha256=judge.judge_prompt_sha256 if judge is not None else None,
        timestamp_utc=_utc_now_iso(),
        tiers=tier_summaries,
        comparison_table=_build_comparison_table(tier_summaries),
    )

    matrix_path = Path(write_matrix_path) if write_matrix_path is not None else (
        out_dir / "eval_ablation_matrix.json"
    )
    _write_json(matrix_path, matrix)
    return matrix


__all__ = [
    "ABLATION_TIERS",
    "AblationMatrixReport",
    "ItemTraceRecord",
    "SolverFn",
    "SolverOutput",
    "TierName",
    "TierSummary",
    "aggregate_tier_reports",
    "run_ablation_matrix",
    "run_tier",
]
