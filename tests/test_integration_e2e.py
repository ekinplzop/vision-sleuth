"""End-to-end cross-phase integration tests (Agent + Provenance + Sandbox + ExpertPool + Server SSE)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from vision_sleuth.agent.state_machine import VisionSleuthAgent
from vision_sleuth.agent.trace import AgentBudget, AgentMode
from vision_sleuth.core.vram_monitor import reset_peak_vram
from vision_sleuth.models import ExpertPool
from vision_sleuth.providers.base import ModelResponse, ToolCall, VLMProvider
from vision_sleuth.server.app import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = REPO_ROOT / "data" / "phase2_samples"


class _ScriptedProvider(VLMProvider):
    """Deterministic multi-turn planner returning a fixed sequence of ModelResponses."""

    provider_name = "scripted"

    def __init__(self, responses: list[ModelResponse]) -> None:
        super().__init__(provider_name="scripted", model="scripted-v1")
        self._responses = list(responses)
        self.calls = 0

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        image_policy: dict[str, Any] | None = None,
    ) -> ModelResponse:
        if self.calls >= len(self._responses):
            return ModelResponse(
                provider=self.provider_name,
                model=self.model,
                content="Fallback answer.",
                tool_calls=[
                    ToolCall(id="tc_end", name="submit_answer", arguments={"answer": "Fallback answer."})
                ],
                prompt_tokens=10,
                completion_tokens=5,
                latency_ms=1.0,
            )
        resp = self._responses[self.calls]
        self.calls += 1
        return resp


class _FakeExpertPool:
    """Minimal Phase 2 ExpertPool-shaped fake for CPU-only E2E tests."""

    def detect(self, image: np.ndarray, text_prompt: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "tool": "grounding_dino",
            "model_version": "fake-dino",
            "image_size": [int(image.shape[1]), int(image.shape[0])],
            "detections": [
                {
                    "bbox_xyxy": [20.0, 20.0, 80.0, 80.0],
                    "bbox_norm": [0.1, 0.1, 0.4, 0.4],
                    "label": "sign",
                    "score": 0.92,
                }
            ],
            "_meta": {"cache_tier": "miss", "latency_ms": 2.0},
        }

    def segment(self, image: np.ndarray, boxes: list[list[float]], **kwargs: Any) -> dict[str, Any]:
        from vision_sleuth.tools.cache import encode_mask

        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        x0, y0, x1, y1 = [int(round(v)) for v in boxes[0]]
        mask[max(0, y0) : min(image.shape[0], y1), max(0, x0) : min(image.shape[1], x1)] = 1
        return {
            "tool": "sam2",
            "model_version": "fake-sam2",
            "image_size": [int(image.shape[1]), int(image.shape[0])],
            "segments": [
                {
                    "prompt_index": 0,
                    "iou_score": 0.94,
                    "area_px": int(mask.sum()),
                    "centroid": [float((x0 + x1) / 2.0), float((y0 + y1) / 2.0)],
                    "bbox_xyxy": list(boxes[0]),
                    "mask": encode_mask(mask),
                }
            ],
            "_meta": {"cache_tier": "miss", "latency_ms": 1.5},
        }

    def ocr(self, image: np.ndarray, **kwargs: Any) -> dict[str, Any]:
        return {
            "tool": "rapid_ocr",
            "model_version": "fake-ocr",
            "image_size": [int(image.shape[1]), int(image.shape[0])],
            "items": [
                {
                    "text": "EXIT 42",
                    "score": 0.97,
                    "quad": [[20.0, 20.0], [90.0, 20.0], [90.0, 40.0], [20.0, 40.0]],
                    "bbox_xyxy": [20.0, 20.0, 90.0, 40.0],
                }
            ],
            "_meta": {"cache_tier": "miss", "latency_ms": 1.0},
        }


def _parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        ev_name = ""
        ev_data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                ev_data = line[len("data:") :].strip()
        if ev_name and ev_data:
            events.append((ev_name, json.loads(ev_data)))
    return events


def _make_full_pipeline_script() -> list[ModelResponse]:
    return [
        ModelResponse(
            provider="scripted",
            model="scripted-v1",
            content="Hypothesis: zoom into central signage area.",
            tool_calls=[
                ToolCall(
                    id="tc_1",
                    name="crop_and_zoom",
                    arguments={"node_id": "root", "bbox": [0.15, 0.15, 0.85, 0.85], "normalized": True},
                )
            ],
            prompt_tokens=100,
            image_tokens=200,
            completion_tokens=40,
            latency_ms=10.0,
        ),
        ModelResponse(
            provider="scripted",
            model="scripted-v1",
            content="Detect signs/billboards inside the crop.",
            tool_calls=[
                ToolCall(
                    id="tc_2",
                    name="detect_objects",
                    arguments={"node_id": "crop_1", "prompt": "billboard. sign.", "overlay_som": False},
                )
            ],
            prompt_tokens=120,
            completion_tokens=30,
            latency_ms=10.0,
        ),
        ModelResponse(
            provider="scripted",
            model="scripted-v1",
            content="Segment region and run OCR inside the crop.",
            tool_calls=[
                ToolCall(
                    id="tc_3",
                    name="segment_region",
                    arguments={"node_id": "crop_1", "bbox": [20, 20, 120, 120], "normalized": False},
                ),
                ToolCall(
                    id="tc_4",
                    name="read_text",
                    arguments={"node_id": "crop_1"},
                ),
            ],
            prompt_tokens=120,
            completion_tokens=30,
            latency_ms=10.0,
        ),
        ModelResponse(
            provider="scripted",
            model="scripted-v1",
            content="Count detected boxes in Python sandbox.",
            tool_calls=[
                ToolCall(
                    id="tc_5",
                    name="run_python_sandbox",
                    arguments={
                        "node_id": "crop_1",
                        "code": "RESULT = {'det_count': len(CONTEXT.get('boxes', []))}",
                    },
                )
            ],
            prompt_tokens=100,
            completion_tokens=25,
            latency_ms=10.0,
        ),
        ModelResponse(
            provider="scripted",
            model="scripted-v1",
            content="Verification complete.",
            tool_calls=[
                ToolCall(
                    id="tc_6",
                    name="submit_answer",
                    arguments={"answer": "Verified signage and detections in root coordinates."},
                )
            ],
            prompt_tokens=80,
            completion_tokens=20,
            latency_ms=10.0,
        ),
    ]


def test_e2e_agent_to_server_sse_replay_cpu(tmp_path: Path) -> None:
    img = np.full((600, 800, 3), 120, dtype=np.uint8)
    cv2.rectangle(img, (200, 150), (500, 400), (255, 255, 255), -1)
    img_path = tmp_path / "scene.png"
    assert cv2.imwrite(str(img_path), img)

    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    trace_path = traces_dir / "e2e_cpu.json"
    evidence_path = tmp_path / "e2e_cpu_evidence.png"

    agent = VisionSleuthAgent(
        provider=_ScriptedProvider(_make_full_pipeline_script()),
        mode=AgentMode.FULL,
        budget=AgentBudget(max_steps=8),
        expert_pool=_FakeExpertPool(),
    )
    trace = agent.run(
        image=img_path,
        query="Locate signage and verify count.",
        trace_out=trace_path,
        evidence_out=evidence_path,
    )
    assert trace.stop_reason == "concluded"
    assert trace_path.is_file()
    assert evidence_path.is_file()

    # Check Phase 2 schema normalization (bbox_xyxy, zlib_b64_u8 mask, cache_hit)
    kinds = {c.kind for c in trace.citations}
    assert {"crop", "detection", "segment", "ocr"}.issubset(kinds)
    seg_cit = next(c for c in trace.citations if c.kind == "segment")
    assert seg_cit.mask_area_px and seg_cit.mask_area_px > 0

    # Replay saved trace through FastAPI SSE workbench backend
    app = create_app(traces_dir=traces_dir, uploads_dir=tmp_path / "uploads")
    client = TestClient(app)
    res = client.post(
        "/api/investigate/stream",
        json={"mode": "replay", "trace_id": "e2e_cpu", "replay_delay_ms": 0},
    )
    assert res.status_code == 200
    events = _parse_sse(res.text)
    assert events[0][0] == "meta"
    assert events[-1][0] == "done"
    assert events[-1][1]["final_answer"] == "Verified signage and detections in root coordinates."


@pytest.mark.gpu
def test_e2e_real_5070ti_agent_and_sse_replay(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    sample_path = SAMPLES_DIR / "small_text_signage.jpg"
    if not sample_path.is_file():
        pytest.skip("Phase 2 sample image not downloaded")

    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    trace_path = traces_dir / "e2e_gpu.json"
    evidence_path = tmp_path / "e2e_gpu_evidence.png"

    pool = ExpertPool(cache_dir=tmp_path / "cache", dtype="bfloat16")
    try:
        reset_peak_vram(0)
        # First crop_and_zoom on 2048x1366 with normalized [0.15..0.85] -> 1434x956 -> resize_2
        script = _make_full_pipeline_script()
        for resp in script[1:]:
            for tc in resp.tool_calls:
                if tc.arguments.get("node_id") == "crop_1":
                    tc.arguments["node_id"] = "resize_2"

        agent = VisionSleuthAgent(
            provider=_ScriptedProvider(script),
            mode=AgentMode.FULL,
            budget=AgentBudget(max_steps=8),
            expert_pool=pool,
        )
        trace = agent.run(
            image=sample_path,
            query="Find billboards and read small signage text.",
            trace_out=trace_path,
            evidence_out=evidence_path,
        )
        assert trace.stop_reason == "concluded"
        assert evidence_path.is_file()
        assert any(c.kind == "detection" for c in trace.citations)
        assert any(c.kind == "segment" and (c.mask_area_px or 0) > 0 for c in trace.citations)
        assert any(c.kind == "ocr" and (c.text or "") for c in trace.citations)

        peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
        assert peak_gb <= 5.0, f"Peak VRAM exceeded 5.0 GB budget: {peak_gb:.3f} GB"

        app = create_app(traces_dir=traces_dir, uploads_dir=tmp_path / "uploads")
        client = TestClient(app)
        res = client.post(
            "/api/investigate/stream",
            json={"mode": "replay", "trace_id": "e2e_gpu", "replay_delay_ms": 0},
        )
        assert res.status_code == 200
        events = _parse_sse(res.text)
        assert events[0][0] == "meta"
        assert events[-1][0] == "done"
    finally:
        pool.unload()
