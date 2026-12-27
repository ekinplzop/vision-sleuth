"""Active visual reasoning state machine for VisionSleuth."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vision_sleuth.agent.loop_guard import LoopGuard
from vision_sleuth.agent.parser import (
    extract_thought_and_hypothesis,
    parse_tool_calls_from_response,
)
from vision_sleuth.agent.prompts import get_system_prompt, get_tool_schemas
from vision_sleuth.agent.trace import (
    AgentBudget,
    AgentMode,
    AgentPhase,
    GroundedCitation,
    ToolExecutionRecord,
    TraceRecord,
    TraceStep,
)
from vision_sleuth.core.config import VisionSleuthConfig
from vision_sleuth.core.provenance import CoordinateProvenanceTree
from vision_sleuth.core.types import BBox
from vision_sleuth.providers.base import (
    ToolCall,
    VLMProvider,
    make_image_message_part,
)
from vision_sleuth.sandbox.runner import SandboxRunner
from vision_sleuth.tools import image_ops
from vision_sleuth.tools.cache import decode_mask

StepCallback = Callable[[TraceStep], None]

_CITATION_COLORS: dict[str, tuple[int, int, int]] = {
    "crop": (255, 220, 0),
    "detection": (66, 133, 244),
    "segment": (15, 180, 95),
    "ocr": (220, 60, 220),
    "annotation": (0, 200, 255),
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_image_and_meta(image: str | Path | np.ndarray) -> tuple[np.ndarray, str, str]:
    if isinstance(image, np.ndarray):
        ok, buf = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Failed to encode input numpy image for hashing")
        return image.copy(), "in_memory.png", _sha256_bytes(buf.tobytes())

    path = Path(image)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")
    raw = path.read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError(f"Failed to decode image file: {path}")
    return decoded, path.name, _sha256_bytes(raw)


def _extract_attr_or_key(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def _to_bbox(raw: Any, label: str | None = None, score: float | None = None) -> BBox | None:
    if isinstance(raw, BBox):
        return BBox(
            x0=raw.x0,
            y0=raw.y0,
            x1=raw.x1,
            y1=raw.y1,
            label=raw.label if raw.label is not None else label,
            score=raw.score if raw.score is not None else score,
        )
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        return BBox(
            x0=float(raw[0]),
            y0=float(raw[1]),
            x1=float(raw[2]),
            y1=float(raw[3]),
            label=label,
            score=score,
        )
    if isinstance(raw, dict) and all(k in raw for k in ("x0", "y0", "x1", "y1")):
        return BBox(
            x0=float(raw["x0"]),
            y0=float(raw["y0"]),
            x1=float(raw["x1"]),
            y1=float(raw["y1"]),
            label=label,
            score=score,
        )
    return None


def _extract_cache_hit(raw: Any) -> bool | None:
    cache_hit = _extract_attr_or_key(raw, "cache_hit", default=None)
    if cache_hit is not None:
        return bool(cache_hit)
    meta = _extract_attr_or_key(raw, "_meta", default=None)
    if isinstance(meta, dict) and "cache_tier" in meta:
        return meta["cache_tier"] in ("l1", "l2")
    return None


def _normalize_detections(raw: Any) -> tuple[list[BBox], bool | None]:
    cache_hit = _extract_cache_hit(raw)
    items = raw
    if not isinstance(raw, (list, tuple)):
        items = _extract_attr_or_key(raw, "detections", "boxes", "items", "results", default=[])
    boxes: list[BBox] = []
    for item in items or []:
        score_raw = _extract_attr_or_key(item, "score", "confidence", default=None)
        score = max(0.0, min(1.0, float(score_raw))) if score_raw is not None else None
        label_raw = _extract_attr_or_key(item, "label", "phrase", "name", default=None)
        label = str(label_raw) if label_raw is not None else None
        bbox_raw = _extract_attr_or_key(item, "bbox_xyxy", "bbox", "box", default=item)
        box = _to_bbox(bbox_raw, label=label, score=score)
        if box is not None:
            boxes.append(box)
    return boxes, cache_hit


def _normalize_segmentation(raw: Any) -> tuple[dict[str, Any], bool | None]:
    cache_hit = _extract_cache_hit(raw)
    item = raw
    masks_list = _extract_attr_or_key(raw, "masks", "segments", default=None)
    if isinstance(masks_list, (list, tuple)) and masks_list:
        item = masks_list[0]
    mask = _extract_attr_or_key(item, "mask", default=None)
    if isinstance(mask, dict) and mask.get("encoding") == "zlib_b64_u8":
        mask = decode_mask(mask)
    area_raw = _extract_attr_or_key(item, "area_px", "area", default=None)
    if area_raw is None and isinstance(mask, np.ndarray):
        area_px = int(np.count_nonzero(mask > 0))
    else:
        area_px = int(area_raw) if area_raw is not None else 0

    score_raw = _extract_attr_or_key(item, "iou_score", "score", "confidence", default=None)
    score = max(0.0, min(1.0, float(score_raw))) if score_raw is not None else None
    bbox_raw = _extract_attr_or_key(item, "bbox_xyxy", "bbox", "box", default=None)
    bbox = _to_bbox(bbox_raw, label="segment", score=score)
    if bbox is None and isinstance(mask, np.ndarray):
        ys, xs = np.where(mask > 0)
        if ys.size > 0:
            bbox = BBox(
                x0=float(xs.min()),
                y0=float(ys.min()),
                x1=float(xs.max() + 1),
                y1=float(ys.max() + 1),
                label="segment",
                score=score,
            )
    centroid_raw = _extract_attr_or_key(item, "centroid", default=None)
    centroid: tuple[float, float] | None = None
    if isinstance(centroid_raw, (list, tuple)) and len(centroid_raw) == 2:
        centroid = (float(centroid_raw[0]), float(centroid_raw[1]))
    elif isinstance(mask, np.ndarray):
        ys, xs = np.where(mask > 0)
        if ys.size > 0:
            centroid = (float(xs.mean()), float(ys.mean()))

    info = {
        "mask": mask if isinstance(mask, np.ndarray) else None,
        "area_px": area_px,
        "bbox": bbox,
        "score": score,
        "centroid": centroid,
    }
    return info, cache_hit


def _normalize_ocr(raw: Any) -> tuple[list[dict[str, Any]], bool | None]:
    cache_hit = _extract_cache_hit(raw)
    items = raw
    if not isinstance(raw, (list, tuple)):
        items = _extract_attr_or_key(raw, "items", "lines", "results", "detections", default=[])
    entries: list[dict[str, Any]] = []
    for item in items or []:
        text = str(_extract_attr_or_key(item, "text", "label", default=""))
        score_raw = _extract_attr_or_key(item, "score", "confidence", default=None)
        score = max(0.0, min(1.0, float(score_raw))) if score_raw is not None else None
        poly_raw = _extract_attr_or_key(item, "polygon", "quad", "points", default=None)
        polygon: list[tuple[float, float]] | None = None
        if isinstance(poly_raw, (list, tuple, np.ndarray)) and len(poly_raw) >= 3:
            polygon = [(float(pt[0]), float(pt[1])) for pt in poly_raw]
        bbox = _to_bbox(
            _extract_attr_or_key(item, "bbox_xyxy", "bbox", "box", default=None),
            label=text,
            score=score,
        )
        if bbox is None and polygon is not None:
            xs = [p[0] for p in polygon]
            ys = [p[1] for p in polygon]
            bbox = BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys), label=text, score=score)
        entries.append({"text": text, "score": score, "bbox": bbox, "polygon": polygon})
    return entries, cache_hit


def _clip_bbox(box: BBox, width: int, height: int) -> BBox:
    return box.clamped(width, height)


def _scale_input_bbox(
    raw_box: Sequence[float],
    width: int,
    height: int,
    normalized: bool,
) -> tuple[float, float, float, float]:
    if len(raw_box) != 4:
        raise ValueError(f"Expected 4-element bbox [x0, y0, x1, y1], got {raw_box}")
    x0, y0, x1, y1 = (float(v) for v in raw_box)
    if normalized:
        x0, x1 = x0 * width, x1 * width
        y0, y1 = y0 * height, y1 * height
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


def render_annotated_evidence(
    image: str | Path | np.ndarray,
    trace: TraceRecord,
    output_path: str | Path,
) -> Path:
    """Render root-frame Grounded Citations onto the original image and save as PNG."""
    root_img, _, _ = _load_image_and_meta(image)
    canvas = root_img.copy()
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(0.85, min(w, h) / 1100.0))
    thickness = max(1, round(min(w, h) / 700.0))

    for cit in trace.citations:
        color = _CITATION_COLORS.get(cit.kind, (0, 200, 255))
        if cit.root_polygon and len(cit.root_polygon) >= 3:
            pts = np.array(
                [[round(px), round(py)] for px, py in cit.root_polygon],
                dtype=np.int32,
            )
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=max(2, thickness))

        b = cit.root_bbox
        x0 = max(0, min(w - 1, round(b.x0)))
        y0 = max(0, min(h - 1, round(b.y0)))
        x1 = max(x0 + 1, min(w, round(b.x1)))
        y1 = max(y0 + 1, min(h, round(b.y1)))
        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), color, max(2, thickness), cv2.LINE_AA)

        label = f"{cit.citation_id}:{cit.label}"
        if cit.score is not None:
            label = f"{label} ({cit.score:.2f})"
        (tw, th), baseline = cv2.getTextSize(label, font, scale, 1)
        ty0 = max(0, y0 - th - baseline - 6)
        tx1 = min(w, x0 + tw + 8)
        cv2.rectangle(canvas, (x0, ty0), (tx1, ty0 + th + baseline + 6), color, -1)
        cv2.putText(
            canvas,
            label,
            (x0 + 4, ty0 + th + 3),
            font,
            scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    footer_h = max(48, round(h * 0.06))
    footer = np.full((footer_h, w, 3), (20, 24, 30), dtype=np.uint8)
    summary = (
        f"Mode={trace.mode.value} | Steps={trace.total_steps} | "
        f"USD=${trace.total_estimated_usd:.4f} | Answer: {trace.final_answer[:100]}"
    )
    cv2.putText(
        footer,
        summary,
        (12, footer_h // 2 + 6),
        font,
        max(0.45, min(0.75, w / 1800.0)),
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    combined = np.vstack([canvas, footer])

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", combined)
    if not ok:
        raise ValueError(f"Failed to encode annotated evidence PNG for {out_path}")
    out_path.write_bytes(buf.tobytes())
    return out_path


class VisionSleuthAgent:
    """Drives `OBSERVE -> HYPOTHESIZE -> ACT -> VERIFY -> CONCLUDE` active vision loop."""

    def __init__(
        self,
        provider: VLMProvider,
        mode: AgentMode = AgentMode.FULL,
        budget: AgentBudget | None = None,
        config: VisionSleuthConfig | None = None,
        expert_pool: Any | None = None,
        sandbox: SandboxRunner | None = None,
        step_callback: StepCallback | None = None,
        image_format: str = "png",
    ) -> None:
        self.provider = provider
        self.mode = AgentMode(mode)
        self.budget = budget or AgentBudget()
        self.config = config or VisionSleuthConfig()
        self.expert_pool = expert_pool
        self.sandbox = sandbox or SandboxRunner(
            default_timeout_s=self.config.sandbox.timeout_s,
            default_max_memory_mb=self.config.sandbox.max_memory_mb,
            max_code_bytes=self.config.sandbox.max_code_bytes,
            max_ast_nodes=self.config.sandbox.max_ast_nodes,
            max_output_chars=self.config.sandbox.max_output_chars,
        )
        self.step_callback = step_callback
        self.image_format = image_format

    def _emit_step(
        self,
        trace: TraceRecord,
        step: TraceStep,
        phase_history: list[str],
    ) -> None:
        trace.steps.append(step)
        if not phase_history or phase_history[-1] != step.phase.value:
            phase_history.append(step.phase.value)
        if self.step_callback is not None:
            self.step_callback(step)

    def _synthesize_budget_answer(self, thoughts: list[str], stop_reason: str) -> str:
        for text in reversed(thoughts):
            cleaned = text.strip()
            if cleaned:
                return f"[Stopped: {stop_reason}] {cleaned[:400]}"
        return f"Unable to complete investigation before stopping ({stop_reason})."

    def run(
        self,
        image: str | Path | np.ndarray,
        query: str,
        evidence_out: str | Path | None = None,
        trace_out: str | Path | None = None,
    ) -> TraceRecord:
        """Execute a complete investigation and return the auditable `TraceRecord`."""
        root_img, image_name, image_sha256 = _load_image_and_meta(image)
        root_h, root_w = root_img.shape[:2]

        tree = CoordinateProvenanceTree(root_width=root_w, root_height=root_h, root_id="root")
        node_images: dict[str, np.ndarray] = {"root": root_img}
        node_boxes: dict[str, list[dict[str, Any]]] = {"root": []}

        trace = TraceRecord(
            image_name=image_name,
            image_sha256=image_sha256,
            image_width=root_w,
            image_height=root_h,
            query=query,
            mode=self.mode,
            provider=self.provider.provider_name,
            model=self.provider.model,
            budget=self.budget,
        )
        phase_history: list[str] = []
        guard = LoopGuard(budget=self.budget)
        citation_counter = 0

        def next_citation_id(prefix: str) -> str:
            nonlocal citation_counter
            citation_counter += 1
            return f"{prefix}_{citation_counter}"

        # Phase 1: OBSERVE — build foveated overview image.
        overview_res = image_ops.foveated_overview(
            root_img,
            tree,
            parent_node_id="root",
            max_side=self.config.foveated.overview_max_side,
            node_id="overview_1",
        )
        node_images[overview_res.node_id] = overview_res.image
        node_boxes[overview_res.node_id] = []

        observe_step = TraceStep(
            step_index=0,
            phase=AgentPhase.OBSERVE,
            thought=(
                f"Prepared foveated overview '{overview_res.node_id}' "
                f"({overview_res.width}x{overview_res.height}) from root ({root_w}x{root_h})."
            ),
            provenance_node_ids=["root", overview_res.node_id],
        )
        self._emit_step(trace, observe_step, phase_history)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": get_system_prompt(self.mode)},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"Question: {query}\n"
                            f"Original root image size: {root_w}x{root_h} (node_id='root'). "
                            f"Overview shown below: {overview_res.width}x{overview_res.height} "
                            f"(node_id='{overview_res.node_id}')."
                        ),
                    },
                    make_image_message_part(overview_res.image, fmt=self.image_format),
                ],
            },
        ]
        tools = get_tool_schemas(self.mode) or None

        # Pure mode: single forward VLM pass with no tools.
        if self.mode == AgentMode.PURE:
            resp = self.provider.generate(messages, tools=None, image_policy="foveated")
            thought, hypothesis = extract_thought_and_hypothesis(resp.content)
            trace.final_answer = resp.content.strip()
            trace.stop_reason = "concluded"
            conclude_step = TraceStep(
                step_index=len(trace.steps),
                phase=AgentPhase.CONCLUDE,
                thought=thought,
                hypothesis=hypothesis,
                prompt_tokens=resp.prompt_tokens,
                image_tokens=resp.image_tokens,
                completion_tokens=resp.completion_tokens,
                estimated_usd=resp.estimated_usd,
                latency_ms=resp.latency_ms,
                raw_tool_calls_json=resp.raw_tool_calls_json,
            )
            self._emit_step(trace, conclude_step, phase_history)
            return self._finalize(
                trace,
                tree,
                phase_history,
                root_img,
                evidence_out=evidence_out,
                trace_out=trace_out,
            )

        current_phase = AgentPhase.OBSERVE
        vlm_calls = 0
        total_usd = 0.0
        json_retries = 0
        accumulated_thoughts: list[str] = []

        while True:
            budget_decision = guard.check_budget(steps_taken=vlm_calls, total_usd=total_usd)
            if not budget_decision.allow_continue:
                stop_reason = budget_decision.stop_reason or "budget_cutoff"
                trace.stop_reason = stop_reason
                trace.final_answer = self._synthesize_budget_answer(
                    accumulated_thoughts, stop_reason
                )
                self._emit_step(
                    trace,
                    TraceStep(
                        step_index=len(trace.steps),
                        phase=AgentPhase.CONCLUDE,
                        thought=budget_decision.warning or stop_reason,
                        guard_event=budget_decision.event,
                    ),
                    phase_history,
                )
                break

            resp = self.provider.generate(messages, tools=tools, image_policy="foveated")
            vlm_calls += 1
            total_usd += resp.estimated_usd

            thought, hypothesis = extract_thought_and_hypothesis(resp.content)
            if thought:
                accumulated_thoughts.append(thought)

            tool_calls, parse_errors, any_repaired = parse_tool_calls_from_response(resp)

            # Recover from unparseable JSON tool calls with a structured retry prompt.
            if parse_errors and not tool_calls:
                json_retries += 1
                guard_event = "json_parse_error"
                step = TraceStep(
                    step_index=len(trace.steps),
                    phase=current_phase if current_phase != AgentPhase.OBSERVE else AgentPhase.HYPOTHESIZE,
                    thought=thought,
                    hypothesis=hypothesis,
                    prompt_tokens=resp.prompt_tokens,
                    image_tokens=resp.image_tokens,
                    completion_tokens=resp.completion_tokens,
                    estimated_usd=resp.estimated_usd,
                    latency_ms=resp.latency_ms,
                    guard_event=guard_event,
                    raw_tool_calls_json=resp.raw_tool_calls_json,
                )
                self._emit_step(trace, step, phase_history)

                if json_retries > self.budget.max_json_retries:
                    trace.stop_reason = "consecutive_tool_errors"
                    trace.final_answer = self._synthesize_budget_answer(
                        accumulated_thoughts, trace.stop_reason
                    )
                    self._emit_step(
                        trace,
                        TraceStep(
                            step_index=len(trace.steps),
                            phase=AgentPhase.CONCLUDE,
                            thought="Exceeded JSON repair retries; concluding.",
                            guard_event="json_retry_exhausted",
                        ),
                        phase_history,
                    )
                    break

                messages.append({"role": "assistant", "content": resp.content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous tool call contained invalid JSON and could not be parsed: "
                            f"{'; '.join(parse_errors)}. Re-emit valid JSON tool arguments or call "
                            "submit_answer with your conclusion."
                        ),
                    }
                )
                continue

            # No tool calls -> treat content as direct final conclusion.
            if not tool_calls:
                final_text = resp.content.strip()
                trace.final_answer = final_text or self._synthesize_budget_answer(
                    accumulated_thoughts, "empty_response"
                )
                trace.stop_reason = "concluded" if final_text else "empty_response"
                self._emit_step(
                    trace,
                    TraceStep(
                        step_index=len(trace.steps),
                        phase=AgentPhase.CONCLUDE,
                        thought=thought,
                        hypothesis=hypothesis,
                        prompt_tokens=resp.prompt_tokens,
                        image_tokens=resp.image_tokens,
                        completion_tokens=resp.completion_tokens,
                        estimated_usd=resp.estimated_usd,
                        latency_ms=resp.latency_ms,
                        guard_event="json_repaired" if any_repaired else None,
                        raw_tool_calls_json=resp.raw_tool_calls_json,
                    ),
                    phase_history,
                )
                break

            json_retries = 0

            # If this is the first planning turn out of OBSERVE and not immediately concluding,
            # record explicit HYPOTHESIZE step with the VLM call's accounting before ACT/VERIFY.
            submitted_call = next((tc for tc in tool_calls if tc.name == "submit_answer"), None)
            if submitted_call is not None and len(tool_calls) == 1:
                ans = str(submitted_call.arguments.get("answer", "")).strip()
                summary = str(submitted_call.arguments.get("summary", "")).strip()
                trace.final_answer = ans or thought
                trace.stop_reason = "concluded"
                self._emit_step(
                    trace,
                    TraceStep(
                        step_index=len(trace.steps),
                        phase=AgentPhase.CONCLUDE,
                        thought=thought or summary,
                        hypothesis=hypothesis,
                        tool_executions=[
                            ToolExecutionRecord(
                                tool_call_id=submitted_call.id,
                                tool_name="submit_answer",
                                arguments=submitted_call.arguments,
                                ok=True,
                                result_summary=ans,
                            )
                        ],
                        prompt_tokens=resp.prompt_tokens,
                        image_tokens=resp.image_tokens,
                        completion_tokens=resp.completion_tokens,
                        estimated_usd=resp.estimated_usd,
                        latency_ms=resp.latency_ms,
                        guard_event="json_repaired" if any_repaired else None,
                        raw_tool_calls_json=resp.raw_tool_calls_json,
                    ),
                    phase_history,
                )
                break

            token_charged_to_hyp = False
            if current_phase == AgentPhase.OBSERVE:
                hyp_step = TraceStep(
                    step_index=len(trace.steps),
                    phase=AgentPhase.HYPOTHESIZE,
                    thought=thought,
                    hypothesis=hypothesis or thought,
                    prompt_tokens=resp.prompt_tokens,
                    image_tokens=resp.image_tokens,
                    completion_tokens=resp.completion_tokens,
                    estimated_usd=resp.estimated_usd,
                    latency_ms=resp.latency_ms,
                    guard_event="json_repaired" if any_repaired else None,
                    raw_tool_calls_json=resp.raw_tool_calls_json,
                )
                self._emit_step(trace, hyp_step, phase_history)
                token_charged_to_hyp = True
                current_phase = AgentPhase.HYPOTHESIZE

            # Record assistant tool call turn in conversation history.
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": resp.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in tool_calls
                ],
            }
            messages.append(assistant_msg)

            # Determine phase of this step based on tools invoked.
            has_verify_tool = any(
                tc.name in {"run_python_sandbox", "segment_region"} for tc in tool_calls
            )
            step_phase = AgentPhase.VERIFY if has_verify_tool else AgentPhase.ACT
            step_index = len(trace.steps)

            executions: list[ToolExecutionRecord] = []
            step_citations: list[GroundedCitation] = []
            step_node_ids: list[str] = []
            guard_events: list[str] = []
            if any_repaired and not token_charged_to_hyp:
                guard_events.append("json_repaired")

            followup_image_parts: list[dict[str, Any]] = []
            should_stop_conclude = False
            concluded_early = False

            for tc in tool_calls:
                if tc.name == "submit_answer":
                    ans = str(tc.arguments.get("answer", "")).strip()
                    trace.final_answer = ans or thought
                    trace.stop_reason = "concluded"
                    executions.append(
                        ToolExecutionRecord(
                            tool_call_id=tc.id,
                            tool_name="submit_answer",
                            arguments=tc.arguments,
                            ok=True,
                            result_summary=ans,
                        )
                    )
                    concluded_early = True
                    continue

                rec, feedback_text, feedback_img, new_cits, evs, stop_now = self._execute_tool(
                    tool_call=tc,
                    tree=tree,
                    node_images=node_images,
                    node_boxes=node_boxes,
                    guard=guard,
                    step_index=step_index,
                    next_citation_id=next_citation_id,
                )
                executions.append(rec)
                step_citations.extend(new_cits)
                trace.citations.extend(new_cits)
                if rec.output_node_id:
                    step_node_ids.append(rec.output_node_id)
                guard_events.extend(evs)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": feedback_text,
                    }
                )
                if feedback_img is not None:
                    followup_image_parts.append(
                        {
                            "type": "text",
                            "text": f"Image returned by {tc.name} (node_id='{rec.output_node_id}').",
                        }
                    )
                    followup_image_parts.append(
                        make_image_message_part(feedback_img, fmt=self.image_format)
                    )

                if stop_now:
                    should_stop_conclude = True
                    trace.stop_reason = "consecutive_tool_errors"
                    break

            action_step = TraceStep(
                step_index=step_index,
                phase=step_phase,
                thought="" if token_charged_to_hyp else thought,
                hypothesis="" if token_charged_to_hyp else hypothesis,
                tool_executions=executions,
                provenance_node_ids=list(dict.fromkeys(step_node_ids)),
                citations=step_citations,
                prompt_tokens=0 if token_charged_to_hyp else resp.prompt_tokens,
                image_tokens=0 if token_charged_to_hyp else resp.image_tokens,
                completion_tokens=0 if token_charged_to_hyp else resp.completion_tokens,
                estimated_usd=0.0 if token_charged_to_hyp else resp.estimated_usd,
                latency_ms=0.0 if token_charged_to_hyp else resp.latency_ms,
                guard_event=";".join(dict.fromkeys(guard_events)) if guard_events else None,
                raw_tool_calls_json="[]" if token_charged_to_hyp else resp.raw_tool_calls_json,
            )
            self._emit_step(trace, action_step, phase_history)
            current_phase = step_phase

            if concluded_early:
                self._emit_step(
                    trace,
                    TraceStep(
                        step_index=len(trace.steps),
                        phase=AgentPhase.CONCLUDE,
                        thought=trace.final_answer,
                    ),
                    phase_history,
                )
                break

            if should_stop_conclude:
                synthesized = ""
                if not accumulated_thoughts:
                    try:
                        force_resp = self.provider.generate(
                            messages
                            + [
                                {
                                    "role": "user",
                                    "content": (
                                        "Tool execution stopped after repeated errors. "
                                        "Provide your best concise final answer directly from the visual evidence already shown."
                                    ),
                                }
                            ],
                            tools=None,
                            image_policy="foveated",
                        )
                        synthesized = force_resp.content.strip()
                    except Exception:  # noqa: BLE001
                        synthesized = ""
                trace.final_answer = synthesized or self._synthesize_budget_answer(
                    accumulated_thoughts, trace.stop_reason
                )
                self._emit_step(
                    trace,
                    TraceStep(
                        step_index=len(trace.steps),
                        phase=AgentPhase.CONCLUDE,
                        thought=(
                            synthesized
                            or f"Stopped after consecutive tool errors ({self.budget.max_consecutive_errors})."
                        ),
                        guard_event="tool_failure_cutoff",
                    ),
                    phase_history,
                )
                break

            if followup_image_parts:
                messages.append({"role": "user", "content": followup_image_parts})

        return self._finalize(
            trace,
            tree,
            phase_history,
            root_img,
            evidence_out=evidence_out,
            trace_out=trace_out,
        )

    def _finalize(
        self,
        trace: TraceRecord,
        tree: CoordinateProvenanceTree,
        phase_history: list[str],
        root_img: np.ndarray,
        evidence_out: str | Path | None = None,
        trace_out: str | Path | None = None,
    ) -> TraceRecord:
        trace.provenance_tree = tree.to_dict()
        trace.metadata["phase_history"] = phase_history
        trace.recompute_totals()
        if evidence_out is not None:
            render_annotated_evidence(root_img, trace, evidence_out)
        if trace_out is not None:
            trace.save_json(trace_out)
        return trace

    def _execute_tool(
        self,
        tool_call: ToolCall,
        tree: CoordinateProvenanceTree,
        node_images: dict[str, np.ndarray],
        node_boxes: dict[str, list[dict[str, Any]]],
        guard: LoopGuard,
        step_index: int,
        next_citation_id: Callable[[str], str],
    ) -> tuple[
        ToolExecutionRecord,
        str,
        np.ndarray | None,
        list[GroundedCitation],
        list[str],
        bool,
    ]:
        t0 = time.perf_counter()
        name = tool_call.name
        args = tool_call.arguments
        events: list[str] = []
        citations: list[GroundedCitation] = []
        feedback_img: np.ndarray | None = None

        allowed_names = {
            "crop_and_zoom",
            "rotate_image",
            "enhance_contrast",
            "draw_coord_grid",
        }
        if self.mode == AgentMode.FULL:
            allowed_names.update(
                {"detect_objects", "segment_region", "read_text", "run_python_sandbox"}
            )

        if name not in allowed_names:
            err = f"Tool '{name}' is not enabled in mode '{self.mode.value}'."
            decision = guard.record_tool_outcome(ok=False)
            if decision.event:
                events.append(decision.event)
            return (
                ToolExecutionRecord(
                    tool_call_id=tool_call.id,
                    tool_name=name,
                    arguments=args,
                    ok=False,
                    error=err,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                ),
                json.dumps({"ok": False, "error": err}),
                None,
                [],
                events,
                not decision.allow_continue,
            )

        try:
            node_id = str(args.get("node_id", "root"))
            if node_id not in node_images:
                raise KeyError(
                    f"Unknown node_id '{node_id}'. Available: {sorted(node_images.keys())}"
                )
            src_img = node_images[node_id]
            src_h, src_w = src_img.shape[:2]

            if name == "crop_and_zoom":
                normalized = bool(args.get("normalized", True))
                max_side = int(args.get("max_side", self.config.foveated.zoom_max_side))
                max_side = min(max_side, self.config.foveated.zoom_max_side)
                bbox_vals = _scale_input_bbox(args["bbox"], src_w, src_h, normalized=normalized)
                res = image_ops.crop_and_zoom(
                    src_img,
                    tree,
                    parent_node_id=node_id,
                    bbox=bbox_vals,
                    max_side=max_side,
                    normalized=False,
                )
                node_images[res.node_id] = res.image
                node_boxes[res.node_id] = []
                feedback_img = res.image

                local_box = BBox(
                    x0=0.0,
                    y0=0.0,
                    x1=float(res.width),
                    y1=float(res.height),
                    label="crop",
                )
                root_box = tree.project_bbox(local_box, res.node_id, "root", clip=True)
                cit = GroundedCitation(
                    citation_id=next_citation_id("crop"),
                    label=res.node_id,
                    source_node_id=res.node_id,
                    source_bbox=local_box,
                    root_bbox=root_box,
                    kind="crop",
                    step_index=step_index,
                )
                citations.append(cit)

                stagnation = guard.record_crop(root_box)
                warning_msg = stagnation.warning
                if stagnation.event:
                    events.append(stagnation.event)

                payload: dict[str, Any] = {
                    "ok": True,
                    "node_id": res.node_id,
                    "parent_node_id": res.parent_node_id,
                    "width": res.width,
                    "height": res.height,
                    "root_bbox": [
                        round(root_box.x0, 2),
                        round(root_box.y0, 2),
                        round(root_box.x1, 2),
                        round(root_box.y1, 2),
                    ],
                }
                if warning_msg:
                    payload["warning"] = warning_msg
                summary = f"Cropped {res.node_id} ({res.width}x{res.height}) -> root {payload['root_bbox']}"
                rec = ToolExecutionRecord(
                    tool_call_id=tool_call.id,
                    tool_name=name,
                    arguments=args,
                    ok=True,
                    result_summary=summary,
                    output_node_id=res.node_id,
                    root_bboxes=[root_box],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                guard.record_tool_outcome(ok=True)
                return rec, json.dumps(payload, ensure_ascii=False), feedback_img, citations, events, False

            if name == "rotate_image":
                angle_deg = float(args["angle_deg"])
                res = image_ops.rotate_image(src_img, tree, parent_node_id=node_id, angle_deg=angle_deg)
                node_images[res.node_id] = res.image
                node_boxes[res.node_id] = []
                feedback_img = res.image
                payload = {
                    "ok": True,
                    "node_id": res.node_id,
                    "angle_deg": angle_deg,
                    "width": res.width,
                    "height": res.height,
                }
                rec = ToolExecutionRecord(
                    tool_call_id=tool_call.id,
                    tool_name=name,
                    arguments=args,
                    ok=True,
                    result_summary=f"Rotated {node_id} by {angle_deg} deg -> {res.node_id}",
                    output_node_id=res.node_id,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                guard.record_tool_outcome(ok=True)
                return rec, json.dumps(payload), feedback_img, citations, events, False

            if name == "enhance_contrast":
                method = str(args.get("method", "clahe"))
                clip_limit = float(args.get("clip_limit", 2.0))
                sharpen = float(args.get("sharpen_strength", 0.0))
                enhanced = image_ops.enhance_contrast(
                    src_img,
                    method=method,
                    clip_limit=clip_limit,
                    sharpen_strength=sharpen,
                )
                # Same pixel geometry as source node: register identity resize node for clear lineage.
                res = image_ops.resize_image(enhanced, tree, parent_node_id=node_id, new_width=src_w, new_height=src_h)
                node_images[res.node_id] = enhanced
                node_boxes[res.node_id] = list(node_boxes.get(node_id, []))
                feedback_img = enhanced
                payload = {
                    "ok": True,
                    "node_id": res.node_id,
                    "method": method,
                    "width": src_w,
                    "height": src_h,
                }
                rec = ToolExecutionRecord(
                    tool_call_id=tool_call.id,
                    tool_name=name,
                    arguments=args,
                    ok=True,
                    result_summary=f"Enhanced contrast ({method}) on {node_id} -> {res.node_id}",
                    output_node_id=res.node_id,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                guard.record_tool_outcome(ok=True)
                return rec, json.dumps(payload), feedback_img, citations, events, False

            if name == "draw_coord_grid":
                rows = int(args.get("rows", 4))
                cols = int(args.get("cols", 4))
                gridded = image_ops.draw_coord_grid(src_img, rows=rows, cols=cols)
                res = image_ops.resize_image(gridded, tree, parent_node_id=node_id, new_width=src_w, new_height=src_h)
                node_images[res.node_id] = gridded
                node_boxes[res.node_id] = list(node_boxes.get(node_id, []))
                feedback_img = gridded
                payload = {
                    "ok": True,
                    "node_id": res.node_id,
                    "rows": rows,
                    "cols": cols,
                }
                rec = ToolExecutionRecord(
                    tool_call_id=tool_call.id,
                    tool_name=name,
                    arguments=args,
                    ok=True,
                    result_summary=f"Drew {rows}x{cols} grid on {node_id} -> {res.node_id}",
                    output_node_id=res.node_id,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                guard.record_tool_outcome(ok=True)
                return rec, json.dumps(payload), feedback_img, citations, events, False

            if name == "detect_objects":
                if self.expert_pool is None:
                    raise RuntimeError("Local expert_pool is not configured for detect_objects.")
                prompt = str(args["prompt"])
                box_thr = float(args.get("box_threshold", 0.30))
                text_thr = float(args.get("text_threshold", 0.25))
                do_som = bool(args.get("overlay_som", True))
                detect_fn = getattr(self.expert_pool, "detect", None) or getattr(
                    self.expert_pool, "detect_objects", None
                )
                if detect_fn is None:
                    raise RuntimeError("expert_pool does not expose detect() method.")
                raw_out = detect_fn(
                    src_img,
                    prompt,
                    box_threshold=box_thr,
                    text_threshold=text_thr,
                )
                det_boxes, cache_hit = _normalize_detections(raw_out)
                root_boxes: list[BBox] = []
                box_records: list[dict[str, Any]] = []
                for idx, local_b in enumerate(det_boxes, start=1):
                    root_b = _clip_bbox(
                        tree.project_bbox(local_b, node_id, "root", clip=True),
                        tree.get_node("root").width,
                        tree.get_node("root").height,
                    )
                    root_boxes.append(root_b)
                    label = local_b.label or prompt
                    citations.append(
                        GroundedCitation(
                            citation_id=next_citation_id("det"),
                            label=f"#{idx} {label}",
                            source_node_id=node_id,
                            source_bbox=local_b,
                            root_bbox=root_b,
                            score=local_b.score,
                            kind="detection",
                            step_index=step_index,
                        )
                    )
                    box_records.append(
                        {
                            "id": idx,
                            "label": label,
                            "score": local_b.score,
                            "local_bbox": list(local_b.as_tuple()),
                            "root_bbox": list(root_b.as_tuple()),
                        }
                    )
                node_boxes[node_id] = box_records

                out_node_id: str | None = node_id
                if do_som and det_boxes:
                    som_img, _markers = image_ops.overlay_som(src_img, det_boxes)
                    feedback_img = som_img
                    res = image_ops.resize_image(
                        som_img, tree, parent_node_id=node_id, new_width=src_w, new_height=src_h
                    )
                    node_images[res.node_id] = som_img
                    node_boxes[res.node_id] = list(box_records)
                    out_node_id = res.node_id

                payload = {
                    "ok": True,
                    "node_id": out_node_id,
                    "count": len(det_boxes),
                    "detections": box_records,
                    "cache_hit": cache_hit,
                }
                rec = ToolExecutionRecord(
                    tool_call_id=tool_call.id,
                    tool_name=name,
                    arguments=args,
                    ok=True,
                    result_summary=f"Detected {len(det_boxes)} object(s) for '{prompt}' on {node_id}",
                    output_node_id=out_node_id,
                    root_bboxes=root_boxes,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    cache_hit=cache_hit,
                )
                guard.record_tool_outcome(ok=True)
                return rec, json.dumps(payload, ensure_ascii=False), feedback_img, citations, events, False

            if name == "segment_region":
                if self.expert_pool is None:
                    raise RuntimeError("Local expert_pool is not configured for segment_region.")
                normalized = bool(args.get("normalized", False))
                box_vals = _scale_input_bbox(args["bbox"], src_w, src_h, normalized=normalized)
                seg_fn = getattr(self.expert_pool, "segment", None) or getattr(
                    self.expert_pool, "segment_region", None
                )
                if seg_fn is None:
                    raise RuntimeError("expert_pool does not expose segment() method.")
                if hasattr(self.expert_pool, "segment"):
                    try:
                        raw_seg = seg_fn(src_img, boxes=[list(box_vals)])
                    except TypeError:
                        raw_seg = seg_fn(src_img, box_vals)
                else:
                    raw_seg = seg_fn(src_img, box_vals)
                seg_info, cache_hit = _normalize_segmentation(raw_seg)
                local_bbox = seg_info["bbox"] or BBox(
                    x0=box_vals[0], y0=box_vals[1], x1=box_vals[2], y1=box_vals[3], label="segment"
                )
                root_bbox = tree.project_bbox(local_bbox, node_id, "root", clip=True)
                root_area_px = seg_info["area_px"]
                mask_arr = seg_info["mask"]
                if isinstance(mask_arr, np.ndarray) and node_id != "root":
                    root_mask = tree.project_mask(mask_arr, node_id, "root")
                    root_area_px = int(np.count_nonzero(root_mask > 0))

                centroid_root: tuple[float, float] | None = None
                if seg_info["centroid"] is not None:
                    cx, cy = seg_info["centroid"]
                    centroid_root = tree.project_point(cx, cy, node_id, "root")

                citations.append(
                    GroundedCitation(
                        citation_id=next_citation_id("seg"),
                        label="segment",
                        source_node_id=node_id,
                        source_bbox=local_bbox,
                        root_bbox=root_bbox,
                        score=seg_info["score"],
                        kind="segment",
                        mask_area_px=root_area_px,
                        step_index=step_index,
                    )
                )
                payload = {
                    "ok": True,
                    "node_id": node_id,
                    "local_area_px": seg_info["area_px"],
                    "root_area_px": root_area_px,
                    "root_bbox": [
                        round(root_bbox.x0, 2),
                        round(root_bbox.y0, 2),
                        round(root_bbox.x1, 2),
                        round(root_bbox.y1, 2),
                    ],
                    "root_centroid": [round(centroid_root[0], 2), round(centroid_root[1], 2)]
                    if centroid_root is not None
                    else None,
                    "score": seg_info["score"],
                    "cache_hit": cache_hit,
                }
                rec = ToolExecutionRecord(
                    tool_call_id=tool_call.id,
                    tool_name=name,
                    arguments=args,
                    ok=True,
                    result_summary=f"Segmented region on {node_id}: root_area_px={root_area_px}",
                    output_node_id=node_id,
                    root_bboxes=[root_bbox],
                    mask_count=1,
                    mask_areas_px=[root_area_px],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    cache_hit=cache_hit,
                )
                guard.record_tool_outcome(ok=True)
                return rec, json.dumps(payload, ensure_ascii=False), None, citations, events, False

            if name == "read_text":
                if self.expert_pool is None:
                    raise RuntimeError("Local expert_pool is not configured for read_text.")
                ocr_fn = getattr(self.expert_pool, "ocr", None) or getattr(
                    self.expert_pool, "read_text", None
                )
                if ocr_fn is None:
                    raise RuntimeError("expert_pool does not expose ocr() method.")
                raw_ocr = ocr_fn(src_img)
                ocr_items, cache_hit = _normalize_ocr(raw_ocr)
                root_boxes = []
                ocr_payload: list[dict[str, Any]] = []
                for entry in ocr_items:
                    local_b = entry["bbox"]
                    root_b = (
                        tree.project_bbox(local_b, node_id, "root", clip=True)
                        if local_b is not None
                        else BBox(x0=0.0, y0=0.0, x1=float(src_w), y1=float(src_h))
                    )
                    root_poly = (
                        [
                            (round(px, 2), round(py, 2))
                            for px, py in tree.project_polygon(entry["polygon"], node_id, "root")
                        ]
                        if entry["polygon"] is not None
                        else None
                    )
                    root_boxes.append(root_b)
                    citations.append(
                        GroundedCitation(
                            citation_id=next_citation_id("ocr"),
                            label=entry["text"][:40],
                            source_node_id=node_id,
                            source_bbox=local_b,
                            root_bbox=root_b,
                            score=entry["score"],
                            kind="ocr",
                            root_polygon=root_poly,
                            text=entry["text"],
                            step_index=step_index,
                        )
                    )
                    ocr_payload.append(
                        {
                            "text": entry["text"],
                            "score": entry["score"],
                            "root_bbox": [
                                round(root_b.x0, 2),
                                round(root_b.y0, 2),
                                round(root_b.x1, 2),
                                round(root_b.y1, 2),
                            ],
                        }
                    )
                payload = {
                    "ok": True,
                    "node_id": node_id,
                    "count": len(ocr_payload),
                    "lines": ocr_payload,
                    "cache_hit": cache_hit,
                }
                rec = ToolExecutionRecord(
                    tool_call_id=tool_call.id,
                    tool_name=name,
                    arguments=args,
                    ok=True,
                    result_summary=f"OCR read {len(ocr_payload)} line(s) on {node_id}",
                    output_node_id=node_id,
                    root_bboxes=root_boxes,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    cache_hit=cache_hit,
                )
                guard.record_tool_outcome(ok=True)
                return rec, json.dumps(payload, ensure_ascii=False), None, citations, events, False

            if name == "run_python_sandbox":
                code = str(args["code"])
                extra_ctx = args.get("context")
                ctx: dict[str, Any] = {
                    "node_id": node_id,
                    "image_width": src_w,
                    "image_height": src_h,
                    "boxes": node_boxes.get(node_id, []),
                }
                if isinstance(extra_ctx, dict):
                    ctx.update(extra_ctx)

                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                try:
                    ok_enc, buf = cv2.imencode(".png", src_img)
                    if not ok_enc:
                        raise RuntimeError("Failed to encode image for sandbox")
                    tmp_path.write_bytes(buf.tobytes())
                    sb_res = self.sandbox.run(code=code, image_path=tmp_path, context=ctx)
                finally:
                    tmp_path.unlink(missing_ok=True)

                payload = {
                    "ok": sb_res.ok,
                    "stdout": sb_res.stdout,
                    "result": sb_res.result,
                    "error_type": sb_res.error_type,
                    "error_message": sb_res.error_message,
                    "timed_out": sb_res.timed_out,
                }
                decision = guard.record_tool_outcome(ok=sb_res.ok)
                if decision.event:
                    events.append(decision.event)
                if decision.warning:
                    payload["warning"] = decision.warning

                rec = ToolExecutionRecord(
                    tool_call_id=tool_call.id,
                    tool_name=name,
                    arguments=args,
                    ok=sb_res.ok,
                    result_summary=(
                        f"Sandbox ok: result={sb_res.result!r}"
                        if sb_res.ok
                        else f"Sandbox failed: {sb_res.error_type}: {sb_res.error_message}"
                    ),
                    error=sb_res.error_message if not sb_res.ok else None,
                    output_node_id=node_id,
                    sandbox_code=code,
                    sandbox_stdout=sb_res.stdout,
                    sandbox_result=sb_res.result,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return (
                    rec,
                    json.dumps(payload, ensure_ascii=False),
                    None,
                    citations,
                    events,
                    not decision.allow_continue,
                )

            raise ValueError(f"Unhandled tool: {name}")

        except Exception as exc:  # noqa: BLE001
            err_msg = f"{type(exc).__name__}: {exc}"
            decision = guard.record_tool_outcome(ok=False)
            if decision.event:
                events.append(decision.event)
            payload = {"ok": False, "error": err_msg}
            if decision.warning:
                payload["warning"] = decision.warning
            rec = ToolExecutionRecord(
                tool_call_id=tool_call.id,
                tool_name=name,
                arguments=args,
                ok=False,
                error=err_msg,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return (
                rec,
                json.dumps(payload, ensure_ascii=False),
                None,
                [],
                events,
                not decision.allow_continue,
            )
