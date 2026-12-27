"""Automated bad-case error taxonomy and Markdown report generator."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

ERROR_CATEGORIES: tuple[str, ...] = (
    "grounding_miss",
    "sam_merge",
    "sandbox_bug",
    "coord_misread",
    "early_stop",
    "planning_drift",
    "counting_error",
    "ocr_error",
    "other",
)

ErrorCategory = Literal[
    "grounding_miss",
    "sam_merge",
    "sandbox_bug",
    "coord_misread",
    "early_stop",
    "planning_drift",
    "counting_error",
    "ocr_error",
    "other",
]

_SANDBOX_KEYWORDS = ("sandbox", "ast_guard", "ast guard", "traceback", "zerodivision", "timeout")
_SAM_KEYWORDS = ("sam", "mask_merge", "merged mask", "sam_merge", "overlap", "connected component")
_GROUNDING_KEYWORDS = ("grounding", "dino", "detect", "zero detection", "no detection", "not found")
_COORD_KEYWORDS = ("coord", "provenance", "bbox", "out of bounds", "invalid crop", "affine", "iou mismatch")
_EARLY_STOP_KEYWORDS = ("early_stop", "early stop", "stopped early", "aborted early", "insufficient evidence")
_DRIFT_KEYWORDS = ("loop_guard", "loop guard", "stagnation", "repeated roi", "max_steps", "planning_drift", "malformed tool")
_OCR_KEYWORDS = ("ocr", "rapidocr", "text", "sign", "label", "word", "letter", "read", "plate", "caption")
_COUNT_KEYWORDS = ("how many", "count", "number of", "total objects", "total items")


class CategorizedError(BaseModel):
    """Single failed evaluation record annotated with a failure category."""

    item_id: str
    category: ErrorCategory
    reason: str
    question: str = ""
    prediction: str = ""
    reference: str = ""
    answer_type: str = "exact"
    steps: int = 0
    error: str | None = None


class TaxonomyReport(BaseModel):
    """Aggregated bad-case taxonomy statistics across failures."""

    total_items: int
    total_failures: int
    counts: dict[str, int] = Field(default_factory=dict)
    percentages: dict[str, float] = Field(default_factory=dict)
    items: list[CategorizedError] = Field(default_factory=list)


def _stringify_blob(record: dict[str, Any]) -> str:
    parts: list[str] = []
    if record.get("error"):
        parts.append(str(record["error"]))
    if record.get("trace"):
        parts.append(json.dumps(record["trace"], ensure_ascii=False))
    if record.get("tool_calls"):
        parts.append(json.dumps(record["tool_calls"], ensure_ascii=False))
    return " ".join(parts).lower()


def _extract_tool_names(record: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for call in record.get("tool_calls") or []:
        if isinstance(call, dict):
            name = call.get("name") or call.get("tool") or call.get("tool_name")
            if name:
                names.append(str(name).lower())
    return names


def _has_zero_detection(record: dict[str, Any]) -> bool:
    for call in record.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        name = str(call.get("name") or call.get("tool") or call.get("tool_name") or "").lower()
        if any(k in name for k in ("grounding", "dino", "detect")):
            if call.get("count") == 0 or call.get("num_boxes") == 0:
                return True
            output = call.get("output")
            if isinstance(output, dict):
                boxes = output["boxes"] if "boxes" in output else output.get("detections")
                if isinstance(boxes, list) and len(boxes) == 0:
                    return True
            elif isinstance(output, list) and len(output) == 0:
                return True
            if str(call.get("status", "")).lower() in {"empty", "not_found", "miss"}:
                return True
    return False


def _has_sam_merge(record: dict[str, Any], blob: str) -> bool:
    for call in record.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        name = str(call.get("name") or call.get("tool") or call.get("tool_name") or "").lower()
        if "sam" in name or "segment" in name:
            if call.get("merged") is True or call.get("merge_warning") is True:
                return True
            output = call.get("output")
            if isinstance(output, dict) and (
                output.get("merged") is True or "merge" in str(output.get("warning", "")).lower()
            ):
                return True
    return ("sam_merge" in blob) or ("merged mask" in blob) or ("mask_merge" in blob) or (
        any(k in blob for k in ("sam", "segment")) and "merge" in blob
    )


def categorize_failure(record: dict[str, Any]) -> CategorizedError:
    """Assign a single failed trace record to one primary error category."""
    item_id = str(record.get("item_id", "unknown"))
    question = str(record.get("question", ""))
    q_lower = question.lower()
    prediction = str(record.get("prediction", ""))
    reference = str(record.get("reference", record.get("answer", "")))
    answer_type = str(record.get("answer_type", "exact"))
    steps = int(record.get("steps", 0) or 0)
    err_text = str(record["error"]) if record.get("error") else None
    blob = _stringify_blob(record)
    tool_names = _extract_tool_names(record)

    explicit = str(record.get("error_category", "")).strip().lower()
    if explicit in ERROR_CATEGORIES:
        return CategorizedError(
            item_id=item_id,
            category=explicit,  # type: ignore[arg-type]
            reason="explicit error_category annotation",
            question=question,
            prediction=prediction,
            reference=reference,
            answer_type=answer_type,
            steps=steps,
            error=err_text,
        )

    # 1. Sandbox execution bugs / AST rejections / timeouts
    if any(t in ("python_sandbox", "sandbox", "run_python") for t in tool_names) and (
        err_text or any(k in blob for k in ("error", "exception", "timeout", "blocked", "violation"))
    ):
        return CategorizedError(
            item_id=item_id,
            category="sandbox_bug",
            reason="python sandbox tool reported error, timeout, or AST block",
            question=question,
            prediction=prediction,
            reference=reference,
            answer_type=answer_type,
            steps=steps,
            error=err_text,
        )
    if any(k in blob for k in _SANDBOX_KEYWORDS):
        return CategorizedError(
            item_id=item_id,
            category="sandbox_bug",
            reason="sandbox error keyword found in trace/error",
            question=question,
            prediction=prediction,
            reference=reference,
            answer_type=answer_type,
            steps=steps,
            error=err_text,
        )

    # 2. SAM mask merging
    if _has_sam_merge(record, blob):
        return CategorizedError(
            item_id=item_id,
            category="sam_merge",
            reason="segmentation mask merge detected in tool output or trace",
            question=question,
            prediction=prediction,
            reference=reference,
            answer_type=answer_type,
            steps=steps,
            error=err_text,
        )

    # 3. GroundingDINO / detector miss
    if _has_zero_detection(record) or (
        any(k in blob for k in ("grounding_miss", "zero detection", "no detection", "missed target"))
    ):
        return CategorizedError(
            item_id=item_id,
            category="grounding_miss",
            reason="detector returned empty boxes or missed target",
            question=question,
            prediction=prediction,
            reference=reference,
            answer_type=answer_type,
            steps=steps,
            error=err_text,
        )

    # 4. Coordinate / provenance misread
    if any(k in blob for k in _COORD_KEYWORDS):
        return CategorizedError(
            item_id=item_id,
            category="coord_misread",
            reason="coordinate/provenance mismatch or out-of-bounds crop",
            question=question,
            prediction=prediction,
            reference=reference,
            answer_type=answer_type,
            steps=steps,
            error=err_text,
        )

    # 5. Planning drift / loop guard / stagnation
    if any(k in blob for k in _DRIFT_KEYWORDS):
        return CategorizedError(
            item_id=item_id,
            category="planning_drift",
            reason="loop guard, stagnation, or malformed planning steps detected",
            question=question,
            prediction=prediction,
            reference=reference,
            answer_type=answer_type,
            steps=steps,
            error=err_text,
        )

    # 6. Early stop before verification/tool use
    trace_dict = record.get("trace") if isinstance(record.get("trace"), dict) else {}
    stop_reason = str(trace_dict.get("stop_reason", "")).lower()
    if (
        any(k in blob for k in _EARLY_STOP_KEYWORDS)
        or (stop_reason in {"early_stop", "premature_conclude"})
        or (steps <= 1 and len(tool_names) == 0 and str(record.get("tier", "")).startswith(("tier2", "tier3", "tier4")))
    ):
        return CategorizedError(
            item_id=item_id,
            category="early_stop",
            reason="concluded with insufficient tool verification or early stop flag",
            question=question,
            prediction=prediction,
            reference=reference,
            answer_type=answer_type,
            steps=steps,
            error=err_text,
        )

    # 7. OCR / small-text reading error
    if any("ocr" in t for t in tool_names) or any(k in q_lower for k in _OCR_KEYWORDS):
        return CategorizedError(
            item_id=item_id,
            category="ocr_error",
            reason="OCR tool invoked or text-reading question failed",
            question=question,
            prediction=prediction,
            reference=reference,
            answer_type=answer_type,
            steps=steps,
            error=err_text,
        )

    # 8. Counting error
    if answer_type == "numeric" or any(k in q_lower for k in _COUNT_KEYWORDS):
        return CategorizedError(
            item_id=item_id,
            category="counting_error",
            reason="numeric/counting prediction did not match reference",
            question=question,
            prediction=prediction,
            reference=reference,
            answer_type=answer_type,
            steps=steps,
            error=err_text,
        )

    # 9. Fallback
    return CategorizedError(
        item_id=item_id,
        category="other",
        reason="unclassified failure",
        question=question,
        prediction=prediction,
        reference=reference,
        answer_type=answer_type,
        steps=steps,
        error=err_text,
    )


def build_error_taxonomy(
    records: Sequence[dict[str, Any]],
    *,
    top_k: int | None = None,
) -> TaxonomyReport:
    """Categorize all failed records (optionally capped to top_k failures)."""
    failures = [rec for rec in records if not bool(rec.get("correct", False))]
    if top_k is not None:
        failures = failures[:top_k]

    categorized = [categorize_failure(rec) for rec in failures]
    counts: dict[str, int] = dict.fromkeys(ERROR_CATEGORIES, 0)
    for item in categorized:
        counts[item.category] = counts.get(item.category, 0) + 1

    total_fail = len(categorized)
    percentages = {
        cat: round((cnt / total_fail) * 100.0, 2) if total_fail else 0.0
        for cat, cnt in counts.items()
    }
    return TaxonomyReport(
        total_items=len(records),
        total_failures=total_fail,
        counts=counts,
        percentages=percentages,
        items=categorized,
    )


def load_traces_from_dir(trace_dir: str | Path) -> list[dict[str, Any]]:
    """Load all per-item trace JSON files from a tier traces directory."""
    root = Path(trace_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Trace directory not found: {root}")
    records: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            records.append(payload)
    return records


def render_taxonomy_markdown(
    report: TaxonomyReport,
    *,
    title: str = "Bad-Case Error Taxonomy",
) -> str:
    """Render a TaxonomyReport as a clean Markdown summary table."""
    examples: dict[str, list[str]] = defaultdict(list)
    for item in report.items:
        if len(examples[item.category]) < 3:
            examples[item.category].append(item.item_id)

    sorted_cats = sorted(
        ERROR_CATEGORIES,
        key=lambda cat: (-report.counts.get(cat, 0), ERROR_CATEGORIES.index(cat)),
    )

    lines = [
        f"# {title}",
        "",
        f"- **Total evaluated items**: {report.total_items}",
        f"- **Total failures categorized**: {report.total_failures}",
        "",
        "| Category | Count | Share (%) | Example Item IDs |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for cat in sorted_cats:
        cnt = report.counts.get(cat, 0)
        pct = report.percentages.get(cat, 0.0)
        sample_str = ", ".join(f"`{eid}`" for eid in examples.get(cat, [])) or "—"
        lines.append(f"| `{cat}` | {cnt} | {pct:.2f}% | {sample_str} |")

    lines.append("")
    return "\n".join(lines)


__all__ = [
    "CategorizedError",
    "ERROR_CATEGORIES",
    "ErrorCategory",
    "TaxonomyReport",
    "build_error_taxonomy",
    "categorize_failure",
    "load_traces_from_dir",
    "render_taxonomy_markdown",
]
