"""Deterministic Mock-VLM tests for VisionSleuth active visual state machine."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from vision_sleuth import cli
from vision_sleuth.agent import (
    AgentBudget,
    AgentMode,
    AgentPhase,
    TraceRecord,
    TraceStep,
    VisionSleuthAgent,
    parse_json_lenient,
    parse_tool_calls_from_response,
    render_annotated_evidence,
)
from vision_sleuth.core.provenance import CoordinateProvenanceTree
from vision_sleuth.providers.base import ModelResponse, ToolCall, VLMProvider


class ScriptedMockProvider(VLMProvider):
    """Deterministic mock VLM yielding pre-scripted `ModelResponse` turns."""

    def __init__(self, responses: list[ModelResponse], model: str = "mock-vlm-1") -> None:
        super().__init__(provider_name="local", model=model, is_local=True)
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        image_policy: str | None = None,
    ) -> ModelResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": tools,
                "image_policy": image_policy,
            }
        )
        if not self._responses:
            return ModelResponse(provider=self.provider_name, model=self.model, content="Done.")
        return self._responses.pop(0)


class FakeExpertPool:
    """Duck-typed stand-in matching Phase 2 ExpertPool conventions."""

    def __init__(self) -> None:
        self.detect_calls = 0
        self.seg_calls = 0
        self.ocr_calls = 0

    def detect(
        self,
        image: np.ndarray,
        prompt: str,
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
    ) -> dict[str, Any]:
        self.detect_calls += 1
        h, w = image.shape[:2]
        return {
            "cache_hit": self.detect_calls > 1,
            "detections": [
                {"bbox": [10.0, 20.0, min(w, 110.0), min(h, 90.0)], "score": 0.92, "label": prompt},
                {"bbox": [120.0, 25.0, min(w, 200.0), min(h, 95.0)], "score": 0.87, "label": prompt},
            ],
        }

    def segment(self, image: np.ndarray, box: Sequence[float]) -> dict[str, Any]:
        self.seg_calls += 1
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        mask[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)] = 1
        return {
            "cache_hit": False,
            "mask": mask,
            "score": 0.95,
        }

    def ocr(self, image: np.ndarray) -> dict[str, Any]:
        self.ocr_calls += 1
        return {
            "cache_hit": False,
            "lines": [
                {
                    "text": "EXIT 42",
                    "score": 0.98,
                    "polygon": [(15.0, 10.0), (95.0, 10.0), (95.0, 40.0), (15.0, 40.0)],
                }
            ],
        }


def _make_sample_image(path: Path, width: int = 1600, height: int = 1200) -> Path:
    img = np.full((height, width, 3), 235, dtype=np.uint8)
    cv2.rectangle(img, (400, 300), (1200, 900), (180, 190, 210), -1)
    cv2.rectangle(img, (420, 320), (520, 390), (20, 50, 200), -1)
    cv2.rectangle(img, (540, 320), (620, 390), (20, 50, 200), -1)
    cv2.putText(img, "EXIT 42", (425, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.imwrite(str(path), img)
    return path


def test_normal_multistep_investigation_full_phases(tmp_path: Path) -> None:
    img_path = _make_sample_image(tmp_path / "scene.png")
    trace_path = tmp_path / "trace.json"
    evidence_path = tmp_path / "evidence.png"

    mock_vlm = ScriptedMockProvider(
        [
            ModelResponse(
                provider="local",
                model="mock-vlm-1",
                content="THOUGHT: The sign is small in the overview.\nHYPOTHESIS: Center region holds the targets.",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="crop_and_zoom",
                        arguments={"bbox": [0.25, 0.25, 0.75, 0.75], "node_id": "root", "normalized": True},
                    )
                ],
                prompt_tokens=300,
                image_tokens=255,
                completion_tokens=40,
                estimated_usd=0.01,
                latency_ms=10.0,
            ),
            ModelResponse(
                provider="local",
                model="mock-vlm-1",
                content="THOUGHT: Detecting targets and reading text inside crop_1.",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="detect_objects",
                        arguments={"prompt": "blue badge", "node_id": "crop_1", "overlay_som": True},
                    ),
                    ToolCall(
                        id="c3",
                        name="read_text",
                        arguments={"node_id": "crop_1"},
                    ),
                ],
                prompt_tokens=400,
                image_tokens=425,
                completion_tokens=50,
                estimated_usd=0.02,
                latency_ms=12.0,
            ),
            ModelResponse(
                provider="local",
                model="mock-vlm-1",
                content="THOUGHT: Verifying count and mask area via sandbox.",
                tool_calls=[
                    ToolCall(
                        id="c4",
                        name="segment_region",
                        arguments={"bbox": [10, 20, 110, 90], "node_id": "crop_1"},
                    ),
                    ToolCall(
                        id="c5",
                        name="run_python_sandbox",
                        arguments={
                            "node_id": "crop_1",
                            "code": "RESULT = {'count': len(CONTEXT['boxes']), 'w': IMAGE.shape[1]}\nprint('verified', RESULT)",
                        },
                    ),
                ],
                prompt_tokens=450,
                image_tokens=425,
                completion_tokens=60,
                estimated_usd=0.02,
                latency_ms=15.0,
            ),
            ModelResponse(
                provider="local",
                model="mock-vlm-1",
                content="THOUGHT: Evidence verified.",
                tool_calls=[
                    ToolCall(
                        id="c6",
                        name="submit_answer",
                        arguments={"answer": "2 blue badges; sign reads EXIT 42.", "confidence": 0.97},
                    )
                ],
                prompt_tokens=350,
                image_tokens=100,
                completion_tokens=30,
                estimated_usd=0.01,
                latency_ms=8.0,
            ),
        ]
    )

    emitted_steps: list[TraceStep] = []
    experts = FakeExpertPool()
    agent = VisionSleuthAgent(
        provider=mock_vlm,
        mode=AgentMode.FULL,
        expert_pool=experts,
        step_callback=emitted_steps.append,
    )
    trace = agent.run(img_path, "How many blue badges and what does the sign say?", evidence_path, trace_path)

    assert trace.stop_reason == "concluded"
    assert trace.final_answer == "2 blue badges; sign reads EXIT 42."
    assert len(emitted_steps) == len(trace.steps)

    phases = {s.phase for s in trace.steps}
    assert phases == {
        AgentPhase.OBSERVE,
        AgentPhase.HYPOTHESIZE,
        AgentPhase.ACT,
        AgentPhase.VERIFY,
        AgentPhase.CONCLUDE,
    }
    assert trace.metadata["phase_history"][0] == "OBSERVE"
    assert trace.metadata["phase_history"][-1] == "CONCLUDE"

    assert experts.detect_calls == 1
    assert experts.seg_calls == 1
    assert experts.ocr_calls == 1

    # Verify exact non-double-counted totals across HYPOTHESIZE/ACT split
    assert trace.total_prompt_tokens == 300 + 400 + 450 + 350
    assert trace.total_completion_tokens == 40 + 50 + 60 + 30
    assert trace.total_estimated_usd == pytest.approx(0.06)

    # Verify sandbox actually ran and read context['boxes']
    sb_exec = next(
        ex for s in trace.steps for ex in s.tool_executions if ex.tool_name == "run_python_sandbox"
    )
    assert sb_exec.ok is True
    assert sb_exec.sandbox_result == {"count": 2, "w": 800}
    assert "verified" in (sb_exec.sandbox_stdout or "")

    assert trace_path.is_file()
    assert evidence_path.is_file()


def test_repeated_roi_triggers_stagnation_warning(tmp_path: Path) -> None:
    img_path = _make_sample_image(tmp_path / "scene.png")
    mock_vlm = ScriptedMockProvider(
        [
            ModelResponse(
                provider="local",
                model="mock-vlm-1",
                content="First zoom.",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="crop_and_zoom",
                        arguments={"bbox": [0.20, 0.20, 0.60, 0.60], "node_id": "root", "normalized": True},
                    )
                ],
            ),
            ModelResponse(
                provider="local",
                model="mock-vlm-1",
                content="Oops repeating almost same zoom.",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="crop_and_zoom",
                        arguments={"bbox": [0.21, 0.20, 0.60, 0.60], "node_id": "root", "normalized": True},
                    )
                ],
            ),
            ModelResponse(
                provider="local",
                model="mock-vlm-1",
                content="Pivoting and concluding.",
                tool_calls=[
                    ToolCall(id="c3", name="submit_answer", arguments={"answer": "Pivoted cleanly."})
                ],
            ),
        ]
    )

    trace = VisionSleuthAgent(provider=mock_vlm, mode=AgentMode.CROP_ONLY).run(img_path, "Inspect region")
    assert any(s.guard_event and "roi_stagnation" in s.guard_event for s in trace.steps)

    # Confirm pivot warning was actually fed back to the model in tool message
    tool_msgs = [m for m in mock_vlm.calls[2]["messages"] if m.get("role") == "tool"]
    assert any("Stagnation detected" in str(m.get("content", "")) for m in tool_msgs)


def test_budget_cutoff_max_steps_and_max_usd(tmp_path: Path) -> None:
    img_path = _make_sample_image(tmp_path / "scene.png")

    # 1. max_steps cutoff
    step_vlm = ScriptedMockProvider(
        [
            ModelResponse(
                provider="local",
                model="mock-vlm-1",
                content="Step 1 crop.",
                tool_calls=[
                    ToolCall(id="c1", name="crop_and_zoom", arguments={"bbox": [0.0, 0.0, 0.4, 0.4]})
                ],
            ),
            ModelResponse(
                provider="local",
                model="mock-vlm-1",
                content="Step 2 crop.",
                tool_calls=[
                    ToolCall(id="c2", name="crop_and_zoom", arguments={"bbox": [0.5, 0.5, 0.9, 0.9]})
                ],
            ),
        ]
    )
    trace_steps = VisionSleuthAgent(
        provider=step_vlm,
        mode=AgentMode.CROP_ONLY,
        budget=AgentBudget(max_steps=1),
    ).run(img_path, "Keep zooming")
    assert trace_steps.stop_reason == "budget_max_steps"
    assert len(step_vlm.calls) == 1
    assert trace_steps.steps[-1].phase == AgentPhase.CONCLUDE

    # 2. max_usd cutoff (must NOT call VLM again after crossing max_usd)
    usd_vlm = ScriptedMockProvider(
        [
            ModelResponse(
                provider="openai",
                model="gpt-4o",
                content="Expensive step 1.",
                estimated_usd=0.05,
                tool_calls=[
                    ToolCall(id="c1", name="crop_and_zoom", arguments={"bbox": [0.0, 0.0, 0.4, 0.4]})
                ],
            ),
            ModelResponse(
                provider="openai",
                model="gpt-4o",
                content="Should never execute.",
                estimated_usd=0.05,
            ),
        ]
    )
    trace_usd = VisionSleuthAgent(
        provider=usd_vlm,
        mode=AgentMode.CROP_ONLY,
        budget=AgentBudget(max_steps=10, max_usd=0.04),
    ).run(img_path, "Check cost guard")
    assert trace_usd.stop_reason == "budget_max_usd"
    assert len(usd_vlm.calls) == 1
    assert trace_usd.total_estimated_usd == pytest.approx(0.05)


def test_malformed_json_auto_repair_and_retry_recovery(tmp_path: Path) -> None:
    # Direct parser auto-repair checks
    val, repaired = parse_json_lenient("```json\n{bbox: [0.1, 0.2, 0.5, 0.6],}\n```")
    assert repaired is True
    assert val == {"bbox": [0.1, 0.2, 0.5, 0.6]}

    resp_with_bad_raw = ModelResponse(
        provider="local",
        model="mock",
        tool_calls=[
            ToolCall(
                id="bad_1",
                name="crop_and_zoom",
                arguments={},
                raw_arguments='{"bbox": [0.1, 0.1, 0.5, 0.5], // trailing comment\n}',
            )
        ],
    )
    parsed_calls, errs, any_rep = parse_tool_calls_from_response(resp_with_bad_raw)
    assert errs == []
    assert any_rep is True
    assert parsed_calls[0].arguments["bbox"] == [0.1, 0.1, 0.5, 0.5]

    # End-to-end recovery: turn 1 unparseable -> retry prompt -> turn 2 valid repaired JSON in text
    img_path = _make_sample_image(tmp_path / "scene.png")
    vlm = ScriptedMockProvider(
        [
            ModelResponse(
                provider="local",
                model="mock-vlm-1",
                content='```json\n{"tool": "crop_and_zoom", "arguments": NOT_JSON\n```',
            ),
            ModelResponse(
                provider="local",
                model="mock-vlm-1",
                content='```json\n{"tool": "submit_answer", "arguments": {"answer": "Recovered!",},}\n```',
            ),
        ]
    )
    trace = VisionSleuthAgent(
        provider=vlm,
        mode=AgentMode.CROP_ONLY,
        budget=AgentBudget(max_json_retries=2),
    ).run(img_path, "Test JSON recovery")
    assert trace.stop_reason == "concluded"
    assert trace.final_answer == "Recovered!"
    assert any(s.guard_event == "json_parse_error" for s in trace.steps)
    assert any(s.guard_event == "json_repaired" for s in trace.steps)


def test_nested_crop_grounded_citation_matches_provenance_tree(tmp_path: Path) -> None:
    img_path = _make_sample_image(tmp_path / "nested.png", width=2000, height=1000)

    vlm = ScriptedMockProvider(
        [
            # Level 1 crop from root: [0.2, 0.1, 0.7, 0.9] -> pixels [400, 100, 1400, 900] (1000x800)
            ModelResponse(
                provider="local",
                model="mock",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="crop_and_zoom",
                        arguments={"bbox": [0.2, 0.1, 0.7, 0.9], "node_id": "root", "normalized": True},
                    )
                ],
            ),
            # Level 2 nested crop from crop_1: pixel [100, 50, 500, 450] (400x400)
            ModelResponse(
                provider="local",
                model="mock",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="crop_and_zoom",
                        arguments={"bbox": [100, 50, 500, 450], "node_id": "crop_1", "normalized": False},
                    )
                ],
            ),
            # Rotate crop_2 by 90 deg clockwise -> crop_2's [x, y] maps cleanly back
            ModelResponse(
                provider="local",
                model="mock",
                tool_calls=[
                    ToolCall(
                        id="c3",
                        name="detect_objects",
                        arguments={"prompt": "widget", "node_id": "crop_2", "overlay_som": False},
                    )
                ],
            ),
            ModelResponse(
                provider="local",
                model="mock",
                tool_calls=[
                    ToolCall(id="c4", name="submit_answer", arguments={"answer": "Found widget."})
                ],
            ),
        ]
    )

    trace = VisionSleuthAgent(provider=vlm, mode=AgentMode.FULL, expert_pool=FakeExpertPool()).run(
        img_path, "Locate widget"
    )
    reconstructed = CoordinateProvenanceTree.from_dict(trace.provenance_tree)

    det_cits = [c for c in trace.citations if c.kind == "detection"]
    assert len(det_cits) == 2

    # Manually expected root coords for crop_1 (400, 100) + crop_2 (100, 50) + detection (10, 20, 110, 90)
    expected_first = (510.0, 170.0, 610.0, 240.0)
    assert det_cits[0].root_bbox.as_tuple() == pytest.approx(expected_first, abs=1e-6)

    for cit in det_cits:
        assert cit.source_bbox is not None
        proj = reconstructed.project_bbox(cit.source_bbox, cit.source_node_id, "root", clip=True)
        assert cit.root_bbox.as_tuple() == pytest.approx(proj.as_tuple(), abs=1e-6)


def test_trace_json_roundtrip_and_evidence_renderer(tmp_path: Path) -> None:
    img_path = _make_sample_image(tmp_path / "roundtrip.png", width=800, height=600)
    vlm = ScriptedMockProvider(
        [
            ModelResponse(
                provider="local",
                model="mock-vlm-1",
                content="Inspecting top-left.",
                tool_calls=[
                    ToolCall(id="c1", name="crop_and_zoom", arguments={"bbox": [0.1, 0.1, 0.5, 0.5]})
                ],
                prompt_tokens=100,
                image_tokens=85,
                completion_tokens=20,
                estimated_usd=0.001,
                latency_ms=5.5,
            ),
            ModelResponse(
                provider="local",
                model="mock-vlm-1",
                content="Looks blue.",
                prompt_tokens=120,
                image_tokens=85,
                completion_tokens=15,
                estimated_usd=0.002,
                latency_ms=4.5,
            ),
        ]
    )
    trace_file = tmp_path / "trace_roundtrip.json"
    trace = VisionSleuthAgent(provider=vlm, mode=AgentMode.CROP_ONLY).run(
        img_path, "What color?", trace_out=trace_file
    )

    loaded = TraceRecord.load_json(trace_file)
    assert loaded.model_dump(mode="json") == trace.model_dump(mode="json")
    assert loaded.total_prompt_tokens == 220
    assert loaded.total_completion_tokens == 35
    assert loaded.total_estimated_usd == pytest.approx(0.003)

    # Confirm valid JSON file
    parsed = json.loads(trace_file.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == "1.0"
    assert parsed["provenance_tree"]["root_id"] == "root"

    out_png = render_annotated_evidence(img_path, loaded, tmp_path / "annotated.png")
    assert out_png.is_file()
    annotated = cv2.imread(str(out_png))
    assert annotated is not None
    assert annotated.shape[1] == 800
    assert annotated.shape[0] > 600


def test_pure_mode_and_crop_only_tool_gating_and_error_cutoff(tmp_path: Path) -> None:
    img_path = _make_sample_image(tmp_path / "gate.png")

    pure_vlm = ScriptedMockProvider(
        [ModelResponse(provider="local", model="mock", content="Direct answer: red.")]
    )
    pure_trace = VisionSleuthAgent(provider=pure_vlm, mode=AgentMode.PURE).run(img_path, "Color?")
    assert pure_trace.mode == AgentMode.PURE
    assert pure_trace.final_answer == "Direct answer: red."
    assert pure_vlm.calls[0]["tools"] is None

    # In crop_only mode, attempting expert tools fails and hits consecutive error cutoff cleanly
    err_vlm = ScriptedMockProvider(
        [
            ModelResponse(
                provider="local",
                model="mock",
                tool_calls=[ToolCall(id="e1", name="detect_objects", arguments={"prompt": "car"})],
            ),
            ModelResponse(
                provider="local",
                model="mock",
                tool_calls=[ToolCall(id="e2", name="read_text", arguments={"node_id": "root"})],
            ),
        ]
    )
    err_trace = VisionSleuthAgent(
        provider=err_vlm,
        mode=AgentMode.CROP_ONLY,
        budget=AgentBudget(max_consecutive_errors=2),
    ).run(img_path, "Test gating")
    assert err_trace.stop_reason == "consecutive_tool_errors"


def test_cli_run_subcommand(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    img_path = _make_sample_image(tmp_path / "cli_test.png")
    trace_out = tmp_path / "cli_trace.json"
    evidence_out = tmp_path / "cli_evidence.png"

    mock_vlm = ScriptedMockProvider(
        [ModelResponse(provider="local", model="mock", content="CLI answer ok.")]
    )
    monkeypatch.setattr(cli, "create_provider", lambda **kwargs: mock_vlm)

    rc = cli.main(
        [
            "run",
            "--image",
            str(img_path),
            "--query",
            "Check CLI?",
            "--provider",
            "local",
            "--model",
            "mock",
            "--mode",
            "pure",
            "--trace-out",
            str(trace_out),
            "--evidence-out",
            str(evidence_out),
        ]
    )
    assert rc == 0
    assert trace_out.is_file()
    assert evidence_out.is_file()
    loaded = TraceRecord.load_json(trace_out)
    assert loaded.final_answer == "CLI answer ok."


def test_zero_forbidden_leakage_tokens_in_agent_package() -> None:
    # Build tokens dynamically so this file stays clean as well.
    forbidden = (
        "ground" + "_truth",
        "gt" + "_answer",
        "gold" + "_answer",
        "correct" + "_option",
        "expected" + "_answer",
    )
    agent_dir = Path(__file__).resolve().parent.parent / "src" / "vision_sleuth" / "agent"
    py_files = sorted(agent_dir.rglob("*.py"))
    assert py_files, "Expected Python modules under src/vision_sleuth/agent"

    hits: list[str] = []
    for path in py_files:
        text = path.read_text(encoding="utf-8").lower()
        for tok in forbidden:
            if tok in text:
                hits.append(f"{path.name}:{tok}")
    assert hits == [], f"Forbidden leakage tokens found: {hits}"
