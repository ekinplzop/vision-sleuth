"""Offline Trace JSON store and zero-API-cost SSE replay generator."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from vision_sleuth.server.schemas import StreamEvent, TraceSummary

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SOM_LABEL_RE = re.compile(r"^#(\d+)\s+(.*)$")


def validate_safe_id(identifier: str) -> str:
    """Validate that an identifier cannot escape its target directory."""
    if not identifier or identifier in {".", ".."}:
        raise ValueError("Invalid identifier.")
    if "/" in identifier or "\\" in identifier or ".." in identifier or "\x00" in identifier:
        raise ValueError("Path traversal or separator characters are not allowed.")
    if not SAFE_ID_RE.fullmatch(identifier):
        raise ValueError("Identifier contains unsupported characters.")
    return identifier


def resolve_safe_child(base_dir: Path, filename: str) -> Path:
    """Resolve ``filename`` strictly inside ``base_dir``."""
    safe_name = validate_safe_id(filename)
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / safe_name).resolve()
    if candidate.parent != base_resolved:
        raise ValueError("Resolved path escapes target directory.")
    return candidate


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        val = float(value)
        return val if val >= 0.0 else default
    except (TypeError, ValueError):
        return default


def _coerce_opt_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        ival = int(value)
        return ival if ival > 0 else None
    except (TypeError, ValueError):
        return None


def _extract_bbox_dict(item: Any, fallback_type: str = "box") -> dict[str, Any] | None:
    """Normalize a bbox/detection/ROI/SoM/Phase 3 Citation dict into a consistent dict."""
    if not isinstance(item, dict):
        return None

    item_type = item.get("type") or item.get("kind") or fallback_type
    raw_label = str(item.get("label") or item.get("text") or "")
    som_id = item.get("som_id") if item.get("som_id") is not None else item.get("id")
    if som_id is None and raw_label:
        match = SOM_LABEL_RE.match(raw_label)
        if match:
            som_id = int(match.group(1))
            raw_label = match.group(2)

    node_id = item.get("node_id") if item.get("node_id") is not None else item.get("source_node_id")
    polygon = item.get("root_polygon") if item.get("root_polygon") is not None else item.get("polygon")
    nested_score: Any = None

    bbox_raw = item.get("bbox")
    root_bbox = item.get("root_bbox")
    source_bbox = item.get("source_bbox")
    if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4:
        x0, y0, x1, y1 = (float(bbox_raw[i]) for i in range(4))
    elif isinstance(root_bbox, dict) and all(k in root_bbox for k in ("x0", "y0", "x1", "y1")):
        x0, y0, x1, y1 = (
            float(root_bbox["x0"]),
            float(root_bbox["y0"]),
            float(root_bbox["x1"]),
            float(root_bbox["y1"]),
        )
        nested_score = root_bbox.get("score")
    elif isinstance(source_bbox, dict) and all(k in source_bbox for k in ("x0", "y0", "x1", "y1")):
        x0, y0, x1, y1 = (
            float(source_bbox["x0"]),
            float(source_bbox["y0"]),
            float(source_bbox["x1"]),
            float(source_bbox["y1"]),
        )
        nested_score = source_bbox.get("score")
    elif all(k in item for k in ("x0", "y0", "x1", "y1")):
        x0, y0, x1, y1 = (float(item["x0"]), float(item["y0"]), float(item["x1"]), float(item["y1"]))
    elif all(k in item for k in ("x", "y", "w", "h")):
        x0, y0 = float(item["x"]), float(item["y"])
        x1, y1 = x0 + float(item["w"]), y0 + float(item["h"])
    elif isinstance(polygon, list):
        return {
            "type": item_type,
            "label": raw_label,
            "score": item.get("score") if item.get("score") is not None else item.get("confidence"),
            "som_id": som_id,
            "node_id": node_id,
            "polygon": polygon,
            "color": item.get("color"),
        }
    else:
        return None

    normalized: dict[str, Any] = {
        "type": item_type,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "bbox": [x0, y0, x1, y1],
        "label": raw_label,
    }
    score = item.get("score")
    if score is None:
        score = item.get("confidence")
    if score is None:
        score = nested_score
    if score is not None:
        normalized["score"] = float(score)
    if som_id is not None:
        normalized["som_id"] = som_id
    if node_id is not None:
        normalized["node_id"] = node_id
    if polygon is not None:
        normalized["polygon"] = polygon
    if item.get("color") is not None:
        normalized["color"] = item["color"]
    return normalized


def _summarize_planned_tool_calls(raw_tool_calls_json: Any) -> str:
    """Build a concise thought summary from Phase 3 ``raw_tool_calls_json``."""
    if not raw_tool_calls_json or not isinstance(raw_tool_calls_json, str):
        return ""
    try:
        calls = json.loads(raw_tool_calls_json)
    except json.JSONDecodeError:
        return ""
    if not isinstance(calls, list) or not calls:
        return ""
    parts: list[str] = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        name = fn.get("name")
        if not name:
            continue
        args = fn.get("arguments")
        if isinstance(args, str) and len(args) > 90:
            args = args[:87] + "..."
        parts.append(f"{name}({args})" if args else f"{name}()")
    if not parts:
        return ""
    return "Planned tool call: " + "; ".join(parts)


def _normalize_step(raw_step: Any, index: int) -> dict[str, Any]:
    """Normalize either a Phase 3 TraceStep dict or a minimal legacy step dict."""
    if not isinstance(raw_step, dict):
        return {
            "step_index": index,
            "stage": "OBSERVE",
            "thought": str(raw_step),
            "tool_name": None,
            "tool_args": {},
            "node_id": None,
            "citations": [],
            "sandbox_code": None,
            "sandbox_stdout": None,
            "tokens": 0,
            "usd": 0.0,
            "latency_ms": 0.0,
        }

    step = dict(raw_step)
    step_idx = step.get("step_index")
    if step_idx is None:
        step_idx = step.get("step")
    step["step_index"] = _coerce_int(step_idx, default=index) if step_idx is not None else index

    stage = step.get("stage") or step.get("phase") or step.get("state") or "ACT"
    step["stage"] = str(stage).upper()

    raw_execs = step.get("tool_executions")
    tool_execs = [item for item in raw_execs if isinstance(item, dict)] if isinstance(raw_execs, list) else []

    thought = (
        step.get("thought")
        or step.get("hypothesis")
        or step.get("reasoning")
        or step.get("message")
        or ""
    )
    if not thought and tool_execs:
        summaries = [str(te.get("result_summary")).strip() for te in tool_execs if te.get("result_summary")]
        if summaries:
            thought = " | ".join(summaries)
    if not thought:
        thought = _summarize_planned_tool_calls(step.get("raw_tool_calls_json"))
    step["thought"] = str(thought)

    tool_name = step.get("tool_name") or step.get("tool") or step.get("action")
    if not tool_name and tool_execs:
        unique_names: list[str] = []
        for te in tool_execs:
            nm = te.get("tool_name")
            if nm and str(nm) not in unique_names:
                unique_names.append(str(nm))
        if unique_names:
            tool_name = ", ".join(unique_names)
    step["tool_name"] = str(tool_name) if tool_name else None

    tool_args = step.get("tool_args")
    if not isinstance(tool_args, dict):
        alt_args = step.get("args") or step.get("arguments") or step.get("params")
        if isinstance(alt_args, dict):
            tool_args = alt_args
        elif tool_execs and isinstance(tool_execs[0].get("arguments"), dict):
            tool_args = tool_execs[0]["arguments"]
        else:
            tool_args = {}
    step["tool_args"] = tool_args

    citations: list[dict[str, Any]] = []
    raw_citations = step.get("citations")
    if isinstance(raw_citations, list):
        for item in raw_citations:
            norm = _extract_bbox_dict(item, fallback_type="box")
            if norm is not None:
                citations.append(norm)

    # Fold legacy separate overlay lists into normalized citations while keeping original keys.
    for key, ctype in (
        ("bboxes", "box"),
        ("detections", "box"),
        ("masks", "mask"),
        ("zoom_rois", "zoom"),
        ("rois", "zoom"),
        ("som_badges", "som"),
        ("som", "som"),
    ):
        seq = step.get(key)
        if isinstance(seq, list):
            for item in seq:
                norm = _extract_bbox_dict(item, fallback_type=ctype)
                if norm is not None:
                    citations.append(norm)

    step["citations"] = citations

    sandbox = step.get("sandbox")
    sandbox_code = step.get("sandbox_code")
    sandbox_stdout = step.get("sandbox_stdout")
    if isinstance(sandbox, dict):
        if not sandbox_code:
            sandbox_code = sandbox.get("code")
        if sandbox_stdout is None:
            sandbox_stdout = sandbox.get("stdout")
    if tool_execs:
        if not sandbox_code:
            for te in tool_execs:
                if te.get("sandbox_code"):
                    sandbox_code = te.get("sandbox_code")
                    break
        if sandbox_stdout is None:
            for te in tool_execs:
                out = te.get("sandbox_stdout")
                if out is not None and out != "":
                    sandbox_stdout = out
                    break
            if sandbox_stdout is None:
                for te in tool_execs:
                    if te.get("sandbox_code") is not None or te.get("sandbox_stdout") is not None:
                        if te.get("error"):
                            sandbox_stdout = te.get("error")
                        elif te.get("sandbox_stdout") is not None:
                            sandbox_stdout = te.get("sandbox_stdout")
                        break
    step["sandbox_code"] = str(sandbox_code) if sandbox_code else None
    step["sandbox_stdout"] = str(sandbox_stdout) if sandbox_stdout is not None else None

    usage = step.get("usage") if isinstance(step.get("usage"), dict) else {}
    tokens = step.get("tokens")
    if tokens is None:
        tokens = step.get("total_tokens")
    if tokens is None:
        prompt_t = _coerce_int(step.get("prompt_tokens", usage.get("prompt_tokens", 0)))
        image_t = _coerce_int(step.get("image_tokens", usage.get("image_tokens", 0)))
        comp_t = _coerce_int(step.get("completion_tokens", usage.get("completion_tokens", 0)))
        # Provider prompt_tokens already includes vision/image tokens; only fall back to image_tokens if prompt_tokens is 0.
        input_t = prompt_t if prompt_t > 0 else image_t
        tokens = usage.get("total_tokens", input_t + comp_t)
    step["tokens"] = _coerce_int(tokens)

    usd = step.get("usd")
    if usd is None:
        usd = step.get("cost_usd", step.get("estimated_usd", usage.get("estimated_usd", 0.0)))
    step["usd"] = round(_coerce_float(usd), 8)

    latency = _coerce_float(step.get("latency_ms", 0.0))
    if latency == 0.0 and tool_execs:
        latency = sum(_coerce_float(te.get("latency_ms", 0.0)) for te in tool_execs)
    step["latency_ms"] = round(latency, 2)
    return step


def normalize_trace(
    raw: dict[str, Any],
    trace_id: str,
    *,
    uploads_dir: Path | None = None,
) -> dict[str, Any]:
    """Normalize Phase 3 ``TraceRecord`` dicts and legacy dicts for UI/replay."""
    data = dict(raw)
    resolved_id = str(data.get("trace_id") or data.get("id") or trace_id)
    data["trace_id"] = resolved_id

    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list):
        raw_steps = data.get("actions") if isinstance(data.get("actions"), list) else []

    steps = [_normalize_step(item, idx) for idx, item in enumerate(raw_steps, start=1)]
    data["steps"] = steps

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    total_tokens = data.get("total_tokens")
    if total_tokens is None and any(
        k in data for k in ("total_prompt_tokens", "total_image_tokens", "total_completion_tokens")
    ):
        tp = _coerce_int(data.get("total_prompt_tokens", 0))
        ti = _coerce_int(data.get("total_image_tokens", 0))
        tc = _coerce_int(data.get("total_completion_tokens", 0))
        # Provider prompt_tokens already includes vision/image tokens; avoid double-counting.
        total_tokens = (tp if tp > 0 else ti) + tc
    if total_tokens is None:
        total_tokens = usage.get("total_tokens")
    if total_tokens is None:
        total_tokens = sum(_coerce_int(s.get("tokens")) for s in steps)
    data["total_tokens"] = _coerce_int(total_tokens)

    total_usd = data.get("total_usd")
    if total_usd is None:
        total_usd = data.get(
            "cost_usd",
            data.get(
                "estimated_usd",
                data.get("total_estimated_usd", usage.get("estimated_usd")),
            ),
        )
    if total_usd is None:
        total_usd = sum(_coerce_float(s.get("usd")) for s in steps)
    data["total_usd"] = round(_coerce_float(total_usd), 8)

    query = data.get("query") or data.get("question") or data.get("prompt") or ""
    data["query"] = str(query)

    title = data.get("title") or (data["query"][:64] if data["query"] else resolved_id)
    data["title"] = str(title)

    final_answer = data.get("final_answer")
    if final_answer is None:
        final_answer = data.get("answer")
    data["final_answer"] = str(final_answer) if final_answer is not None else None

    image_meta = data.get("image") if isinstance(data.get("image"), dict) else {}
    image_url = data.get("image_url") or image_meta.get("url")
    if not image_url and uploads_dir is not None:
        raw_image_name = data.get("image_name")
        if isinstance(raw_image_name, str) and raw_image_name:
            try:
                candidate = resolve_safe_child(uploads_dir, raw_image_name)
                if candidate.is_file():
                    image_url = f"/api/uploads/{candidate.name}"
            except ValueError:
                pass
    data["image_url"] = image_url
    data["image_width"] = _coerce_opt_int(data.get("image_width") or image_meta.get("width"))
    data["image_height"] = _coerce_opt_int(data.get("image_height") or image_meta.get("height"))

    if data.get("mode") is not None:
        data["mode"] = str(data["mode"])
    if data.get("provider") is not None:
        data["provider"] = str(data["provider"])
    if data.get("model") is not None:
        data["model"] = str(data["model"])
    if data.get("created_at") is not None:
        data["created_at"] = str(data["created_at"])

    return data


def summarize_trace(
    raw: dict[str, Any],
    trace_id: str,
    filename: str | None = None,
    *,
    uploads_dir: Path | None = None,
) -> TraceSummary:
    """Create a ``TraceSummary`` from a raw trace payload."""
    norm = normalize_trace(raw, trace_id=trace_id, uploads_dir=uploads_dir)
    return TraceSummary(
        trace_id=norm["trace_id"],
        title=norm["title"],
        query=norm["query"],
        mode=norm.get("mode"),
        provider=norm.get("provider"),
        model=norm.get("model"),
        step_count=len(norm["steps"]),
        total_tokens=norm["total_tokens"],
        total_usd=norm["total_usd"],
        final_answer=norm.get("final_answer"),
        image_url=norm.get("image_url"),
        image_width=norm.get("image_width"),
        image_height=norm.get("image_height"),
        created_at=norm.get("created_at"),
        filename=filename,
    )


class TraceStore:
    """Read-only filesystem store for offline Trace JSON files."""

    def __init__(self, traces_dir: Path, uploads_dir: Path | None = None) -> None:
        self.traces_dir = traces_dir
        self.uploads_dir = uploads_dir

    def _iter_json_files(self) -> list[Path]:
        if not self.traces_dir.is_dir():
            return []
        return sorted(p for p in self.traces_dir.glob("*.json") if p.is_file())

    def _read_json_dict(self, path: Path) -> dict[str, Any] | None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def list_summaries(self) -> list[TraceSummary]:
        """List summaries for all valid Trace JSON files in ``traces_dir``."""
        summaries: dict[str, TraceSummary] = {}
        for path in self._iter_json_files():
            payload = self._read_json_dict(path)
            if payload is None:
                continue
            summary = summarize_trace(
                payload,
                trace_id=path.stem,
                filename=path.name,
                uploads_dir=self.uploads_dir,
            )
            summaries[summary.trace_id] = summary
        return [summaries[key] for key in sorted(summaries)]

    def load_trace(self, trace_id: str) -> dict[str, Any]:
        """Load and normalize a single trace by ID (path-traversal safe)."""
        safe_id = validate_safe_id(trace_id)
        if not self.traces_dir.is_dir():
            raise FileNotFoundError(f"Trace not found: {safe_id}")

        filename = safe_id if safe_id.endswith(".json") else f"{safe_id}.json"
        direct = resolve_safe_child(self.traces_dir, filename)
        if direct.is_file():
            payload = self._read_json_dict(direct)
            if payload is None:
                raise FileNotFoundError(f"Trace file is unreadable: {safe_id}")
            return normalize_trace(payload, trace_id=direct.stem, uploads_dir=self.uploads_dir)

        # Fallback: match by embedded ``trace_id`` / ``id`` inside valid JSON files.
        for path in self._iter_json_files():
            payload = self._read_json_dict(path)
            if payload is None:
                continue
            embedded_id = str(payload.get("trace_id") or payload.get("id") or path.stem)
            if embedded_id == safe_id or path.stem == safe_id:
                return normalize_trace(payload, trace_id=path.stem, uploads_dir=self.uploads_dir)

        raise FileNotFoundError(f"Trace not found: {safe_id}")


async def iter_replay_events(
    trace: dict[str, Any],
    *,
    trace_id: str | None = None,
    delay_ms: int = 0,
) -> AsyncIterator[StreamEvent]:
    """Yield structured SSE replay events (``meta``, ``step``, ``done``)."""
    resolved_id = trace_id or str(trace.get("trace_id") or "replay")
    norm = normalize_trace(trace, trace_id=resolved_id)
    steps: list[dict[str, Any]] = norm["steps"]

    yield StreamEvent(
        event="meta",
        data={
            "trace_id": norm["trace_id"],
            "title": norm["title"],
            "mode": "replay",
            "source_mode": norm.get("mode"),
            "query": norm["query"],
            "provider": norm.get("provider"),
            "model": norm.get("model"),
            "step_count": len(steps),
            "total_tokens": norm["total_tokens"],
            "total_usd": norm["total_usd"],
            "image_url": norm.get("image_url"),
            "image_width": norm.get("image_width"),
            "image_height": norm.get("image_height"),
            "created_at": norm.get("created_at"),
        },
    )

    cumulative_tokens = 0
    cumulative_usd = 0.0
    for idx, step in enumerate(steps, start=1):
        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000.0)
        cumulative_tokens += _coerce_int(step.get("tokens"))
        cumulative_usd = round(cumulative_usd + _coerce_float(step.get("usd")), 8)
        payload = dict(step)
        payload["step_index"] = step.get("step_index", idx)
        payload["total_steps"] = len(steps)
        payload["cumulative_tokens"] = cumulative_tokens
        payload["cumulative_usd"] = cumulative_usd
        yield StreamEvent(event="step", data=payload)

    yield StreamEvent(
        event="done",
        data={
            "trace_id": norm["trace_id"],
            "mode": "replay",
            "status": "completed",
            "step_count": len(steps),
            "total_tokens": norm["total_tokens"],
            "total_usd": norm["total_usd"],
            "final_answer": norm.get("final_answer"),
        },
    )
