"""Tests for Phase 6 FastAPI + SSE Visual Detective Workbench backend."""

from __future__ import annotations

import io
import json
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from vision_sleuth.server import InvestigateRequest, StreamEvent, create_app

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_png_bytes(width: int = 64, height: int = 48, color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        assert data_lines, f"SSE block missing data line: {block!r}"
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _write_sample_traces(traces_dir: Path) -> None:
    traces_dir.mkdir(parents=True, exist_ok=True)
    phase3_trace = {
        "trace_id": "case_counting_01",
        "title": "Harbor Container Count",
        "query": "How many red containers are stacked on pier B?",
        "mode": "full",
        "provider": "gemini",
        "model": "gemini-2.5-pro",
        "image_width": 1920,
        "image_height": 1080,
        "created_at": "2026-12-27T00:00:00Z",
        "final_answer": "There are 4 red containers on pier B.",
        "steps": [
            {
                "step_index": 1,
                "stage": "OBSERVE",
                "thought": "Inspect overview image and localize pier B.",
                "tool_name": "crop_and_zoom",
                "tool_args": {"bbox": [100, 200, 900, 800]},
                "node_id": "node_1",
                "citations": [
                    {"type": "zoom", "x0": 100, "y0": 200, "x1": 900, "y1": 800, "label": "pier B"}
                ],
                "tokens": 350,
                "usd": 0.0012,
                "latency_ms": 420.5,
            },
            {
                "step_index": 2,
                "stage": "VERIFY",
                "thought": "Count detected red containers in Python sandbox.",
                "tool_name": "sandbox_exec",
                "tool_args": {"lang": "python"},
                "citations": [
                    {"type": "box", "x0": 200, "y0": 300, "x1": 320, "y1": 400, "label": "container", "score": 0.94, "som_id": 1},
                    {"type": "mask", "polygon": [[200, 300], [320, 300], [320, 400], [200, 400]], "label": "mask_1"},
                ],
                "sandbox_code": "count = len(detections)\nprint(count)",
                "sandbox_stdout": "4\n",
                "tokens": 250,
                "usd": 0.0008,
                "latency_ms": 180.0,
            },
        ],
    }
    legacy_trace = {
        "id": "legacy_01",
        "question": "What does the tiny sign say?",
        "answer": "EXIT 4B",
        "actions": [
            {
                "reasoning": "Zoom into upper-right corner.",
                "tool": "rapid_ocr",
                "detections": [{"bbox": [10, 20, 110, 60], "text": "EXIT 4B", "confidence": 0.98}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "estimated_usd": 0.0005},
            }
        ],
    }
    (traces_dir / "case_counting_01.json").write_text(json.dumps(phase3_trace), encoding="utf-8")
    (traces_dir / "legacy_01.json").write_text(json.dumps(legacy_trace), encoding="utf-8")
    (traces_dir / "corrupt.json").write_text("{not valid json", encoding="utf-8")


def test_health_endpoint(tmp_path: Path) -> None:
    app = create_app(
        traces_dir=tmp_path / "traces",
        uploads_dir=tmp_path / "uploads",
        web_dir=REPO_ROOT / "web",
    )
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    payload = res.json()
    assert payload["status"] == "ok"
    assert isinstance(payload["version"], str) and payload["version"]
    assert isinstance(payload["cuda_available"], bool)
    assert "vram" in payload
    assert payload["vram"]["available"] == payload["cuda_available"]


def test_health_cpu_fallback(tmp_path: Path, monkeypatch: Any) -> None:
    import importlib

    server_app_mod = importlib.import_module("vision_sleuth.server.app")

    monkeypatch.setattr(
        server_app_mod,
        "_get_vram_snapshot",
        lambda: server_app_mod.VRAMSnapshot(available=False),
    )
    app = create_app(traces_dir=tmp_path / "traces", uploads_dir=tmp_path / "uploads")
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    payload = res.json()
    assert payload["cuda_available"] is False
    assert payload["vram"]["total_gb"] == 0.0


def test_upload_valid_and_invalid_files(tmp_path: Path) -> None:
    uploads_dir = tmp_path / "uploads"
    app = create_app(traces_dir=tmp_path / "traces", uploads_dir=uploads_dir)
    client = TestClient(app)

    # Valid PNG
    png_bytes = _make_png_bytes(width=80, height=50)
    res = client.post(
        "/api/upload",
        files={"file": ("sample.png", png_bytes, "image/png")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["width"] == 80
    assert data["height"] == 50
    assert data["size_bytes"] == len(png_bytes)
    assert data["content_type"] == "image/png"
    assert data["image_url"] == f"/api/uploads/{data['file_id']}"

    # Fetch uploaded image safely
    get_res = client.get(data["image_url"])
    assert get_res.status_code == 200
    assert get_res.content == png_bytes

    # Reject non-image MIME type
    bad_mime = client.post(
        "/api/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert bad_mime.status_code == 400

    # Reject spoofed .png with invalid bytes
    spoofed = client.post(
        "/api/upload",
        files={"file": ("evil.png", b"not actually a png", "image/png")},
    )
    assert spoofed.status_code == 400

    # Reject empty image
    empty = client.post(
        "/api/upload",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert empty.status_code == 400

    # Reject path traversal and missing upload
    assert client.get("/api/uploads/..%2F..%2Fsecret.png").status_code == 400
    assert client.get("/api/uploads/nonexistent.png").status_code == 404


def test_traces_list_get_and_path_traversal(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    _write_sample_traces(traces_dir)
    app = create_app(traces_dir=traces_dir, uploads_dir=tmp_path / "uploads")
    client = TestClient(app)

    list_res = client.get("/api/traces")
    assert list_res.status_code == 200
    summaries = list_res.json()
    ids = {item["trace_id"] for item in summaries}
    assert ids == {"case_counting_01", "legacy_01"}

    # Fetch Phase 3 trace
    detail_res = client.get("/api/traces/case_counting_01")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["total_tokens"] == 600
    assert detail["final_answer"] == "There are 4 red containers on pier B."
    assert len(detail["steps"]) == 2
    assert detail["steps"][1]["sandbox_stdout"] == "4\n"

    # Fetch normalized legacy trace
    legacy_res = client.get("/api/traces/legacy_01")
    assert legacy_res.status_code == 200
    legacy = legacy_res.json()
    assert legacy["query"] == "What does the tiny sign say?"
    assert legacy["final_answer"] == "EXIT 4B"
    assert legacy["total_tokens"] == 150
    assert len(legacy["steps"][0]["citations"]) == 1
    assert legacy["steps"][0]["citations"][0]["label"] == "EXIT 4B"

    # Missing trace -> 404
    assert client.get("/api/traces/missing_trace_id").status_code == 404

    # Path traversal blocked -> 400 (httpx normalizes unencoded '/..' to '/api/' -> 404)
    assert client.get("/api/traces/..%2F..%2Fetc%2Fpasswd").status_code == 400
    assert client.get("/api/traces/..%5Csecret").status_code == 400
    assert client.get("/api/traces/%2e%2e").status_code == 400
    assert client.get("/api/traces/..").status_code in {400, 404}


def test_sse_replay_stream(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    _write_sample_traces(traces_dir)
    app = create_app(traces_dir=traces_dir, uploads_dir=tmp_path / "uploads")
    client = TestClient(app)

    res = client.post(
        "/api/investigate/stream",
        json={"mode": "replay", "trace_id": "case_counting_01", "replay_delay_ms": 0},
    )
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(res.text)
    event_names = [name for name, _ in events]
    assert event_names == ["meta", "step", "step", "done"]

    meta = events[0][1]
    assert meta["trace_id"] == "case_counting_01"
    assert meta["mode"] == "replay"
    assert meta["step_count"] == 2

    step1 = events[1][1]
    step2 = events[2][1]
    assert step1["cumulative_tokens"] == 350
    assert step2["cumulative_tokens"] == 600
    assert step2["sandbox_code"] == "count = len(detections)\nprint(count)"

    done = events[3][1]
    assert done["status"] == "completed"
    assert done["total_tokens"] == 600
    assert done["final_answer"] == "There are 4 red containers on pier B."

    # Error handling for invalid/missing replay IDs
    assert client.post("/api/investigate/stream", json={"mode": "replay"}).status_code == 400
    assert client.post("/api/investigate/stream", json={"mode": "replay", "trace_id": "missing"}).status_code == 404
    assert client.post("/api/investigate/stream", json={"mode": "replay", "trace_id": "../evil"}).status_code == 400


def test_sse_live_runner_async_and_sync(tmp_path: Path) -> None:
    async def async_runner(req: InvestigateRequest, image_path: Path | None) -> AsyncIterator[StreamEvent]:
        yield StreamEvent(event="meta", data={"mode": req.mode, "query": req.query, "has_image": image_path is not None})
        yield StreamEvent(event="step", data={"step_index": 1, "stage": "OBSERVE", "thought": "Live step", "tokens": 42, "usd": 0.0001})
        yield StreamEvent(event="done", data={"status": "completed", "final_answer": "42", "total_tokens": 42, "total_usd": 0.0001})

    app = create_app(traces_dir=tmp_path / "traces", uploads_dir=tmp_path / "uploads", live_runner=async_runner)
    client = TestClient(app)

    res = client.post(
        "/api/investigate/stream",
        json={"mode": "full", "query": "Answer to life?"},
    )
    assert res.status_code == 200
    events = _parse_sse(res.text)
    assert [name for name, _ in events] == ["meta", "step", "done"]
    assert events[0][1]["mode"] == "full"
    assert events[2][1]["final_answer"] == "42"

    # Sync generator yielding raw dicts
    def sync_runner(req: InvestigateRequest, _image_path: Path | None) -> Iterator[dict[str, Any]]:
        yield {"event": "meta", "data": {"mode": req.mode}}
        yield {"event": "done", "data": {"final_answer": "ok"}}

    sync_app = create_app(traces_dir=tmp_path / "traces", uploads_dir=tmp_path / "uploads", live_runner=sync_runner)
    sync_client = TestClient(sync_app)
    sync_res = sync_client.post("/api/investigate/stream", json={"mode": "crop_only", "query": "check"})
    assert sync_res.status_code == 200
    sync_events = _parse_sse(sync_res.text)
    assert [name for name, _ in sync_events] == ["meta", "done"]

    # Missing live_runner emits structured SSE error
    no_runner_app = create_app(traces_dir=tmp_path / "traces", uploads_dir=tmp_path / "uploads", live_runner=None)
    no_runner_client = TestClient(no_runner_app)
    err_res = no_runner_client.post("/api/investigate/stream", json={"mode": "full", "query": "test"})
    assert err_res.status_code == 200
    err_events = _parse_sse(err_res.text)
    assert err_events[0][0] == "error"
    assert err_events[0][1]["code"] == "live_runner_unavailable"

    # Exception in live_runner emits structured SSE error
    def failing_runner(_req: InvestigateRequest, _image_path: Path | None) -> Iterator[StreamEvent]:
        raise RuntimeError("boom")
        yield  # pragma: no cover

    fail_app = create_app(traces_dir=tmp_path / "traces", uploads_dir=tmp_path / "uploads", live_runner=failing_runner)
    fail_client = TestClient(fail_app)
    fail_res = fail_client.post("/api/investigate/stream", json={"mode": "pure", "query": "test"})
    assert fail_res.status_code == 200
    fail_events = _parse_sse(fail_res.text)
    assert fail_events[0][0] == "error"
    assert fail_events[0][1]["code"] == "live_runner_error"
    assert "boom" in fail_events[0][1]["message"]


def test_static_frontend_served(tmp_path: Path) -> None:
    app = create_app(
        traces_dir=tmp_path / "traces",
        uploads_dir=tmp_path / "uploads",
        web_dir=REPO_ROOT / "web",
    )
    client = TestClient(app)

    index_res = client.get("/")
    assert index_res.status_code == 200
    assert "text/html" in index_res.headers["content-type"]
    assert "VisionSleuth" in index_res.text
    assert "evidenceCanvas" in index_res.text

    css_res = client.get("/styles.css")
    assert css_res.status_code == 200
    assert "text/css" in css_res.headers["content-type"]

    js_res = client.get("/app.js")
    assert js_res.status_code == 200
    assert "javascript" in js_res.headers["content-type"]


def test_phase3_trace_record_normalization_and_image_resolution(tmp_path: Path) -> None:
    traces_dir = tmp_path / "traces"
    uploads_dir = tmp_path / "uploads"
    traces_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir.mkdir(parents=True, exist_ok=True)

    image_name = "sample_street.png"
    (uploads_dir / image_name).write_bytes(_make_png_bytes(width=128, height=96))

    phase3_record = {
        "trace_id": "abc123def456",
        "schema_version": "1.0",
        "created_at": "2026-12-27T04:59:38Z",
        "image_name": image_name,
        "image_width": 2048,
        "image_height": 1365,
        "query": "Count hanging traffic lights.",
        "mode": "full",
        "provider": "openai",
        "model": "gpt-6.3-astra",
        "final_answer": "I count 2 traffic lights.",
        "total_prompt_tokens": 1000,
        "total_image_tokens": 425,
        "total_completion_tokens": 75,
        "total_estimated_usd": 0.012345,
        "steps": [
            {
                "step_index": 0,
                "phase": "OBSERVE",
                "thought": "Prepared overview.",
                "tool_executions": [],
                "citations": [],
                "prompt_tokens": 0,
                "image_tokens": 0,
                "completion_tokens": 0,
                "estimated_usd": 0.0,
                "latency_ms": 0.0,
            },
            {
                "step_index": 1,
                "phase": "HYPOTHESIZE",
                "thought": "",
                "tool_executions": [],
                "citations": [],
                "prompt_tokens": 500,
                "image_tokens": 425,
                "completion_tokens": 25,
                "estimated_usd": 0.005,
                "latency_ms": 1200.0,
                "raw_tool_calls_json": json.dumps(
                    [
                        {
                            "type": "function",
                            "function": {
                                "name": "crop_and_zoom",
                                "arguments": '{"bbox":[0.2,0.3,0.8,0.7]}',
                            },
                        }
                    ]
                ),
            },
            {
                "step_index": 2,
                "phase": "ACT",
                "thought": "",
                "tool_executions": [
                    {
                        "tool_name": "detect_objects",
                        "arguments": {"prompt": "traffic light"},
                        "ok": True,
                        "result_summary": "Detected 1 traffic light on crop_1.",
                        "latency_ms": 115.5,
                    }
                ],
                "citations": [
                    {
                        "citation_id": "crop_1",
                        "label": "crop_1",
                        "source_node_id": "crop_1",
                        "source_bbox": {"x0": 0.0, "y0": 0.0, "x1": 400.0, "y1": 300.0},
                        "root_bbox": {"x0": 400.0, "y0": 300.0, "x1": 800.0, "y1": 600.0},
                        "score": None,
                        "kind": "crop",
                    },
                    {
                        "citation_id": "det_1",
                        "label": "#1 hanging traffic light",
                        "source_node_id": "crop_1",
                        "source_bbox": {"x0": 10.0, "y0": 20.0, "x1": 50.0, "y1": 80.0, "score": 0.41},
                        "root_bbox": {"x0": 410.0, "y0": 320.0, "x1": 450.0, "y1": 380.0, "score": 0.41},
                        "score": 0.41,
                        "kind": "detection",
                    },
                ],
                "prompt_tokens": 0,
                "image_tokens": 0,
                "completion_tokens": 0,
                "estimated_usd": 0.0,
                "latency_ms": 0.0,
            },
            {
                "step_index": 3,
                "phase": "VERIFY",
                "thought": "",
                "tool_executions": [
                    {
                        "tool_name": "run_python_sandbox",
                        "arguments": {"code": "print(2)"},
                        "ok": True,
                        "result_summary": "Sandbox ok: result=2",
                        "sandbox_code": "print(2)",
                        "sandbox_stdout": "2\n",
                        "latency_ms": 140.0,
                    }
                ],
                "citations": [],
                "prompt_tokens": 500,
                "image_tokens": 0,
                "completion_tokens": 50,
                "estimated_usd": 0.007345,
                "latency_ms": 950.0,
            },
        ],
    }
    (traces_dir / "phase3_sample.json").write_text(json.dumps(phase3_record), encoding="utf-8")

    app = create_app(traces_dir=traces_dir, uploads_dir=uploads_dir)
    client = TestClient(app)

    summaries = client.get("/api/traces").json()
    assert len(summaries) == 1
    assert summaries[0]["image_url"] == f"/api/uploads/{image_name}"
    assert summaries[0]["total_tokens"] == 1075
    assert summaries[0]["total_usd"] == 0.012345
    assert summaries[0]["filename"] == "phase3_sample.json"

    detail = client.get("/api/traces/phase3_sample").json()
    assert detail["image_url"] == f"/api/uploads/{image_name}"
    assert detail["total_tokens"] == 1075
    assert detail["total_usd"] == 0.012345

    step1 = detail["steps"][1]
    assert step1["tokens"] == 525
    assert "crop_and_zoom" in step1["thought"]

    step2 = detail["steps"][2]
    assert step2["tool_name"] == "detect_objects"
    assert step2["thought"] == "Detected 1 traffic light on crop_1."
    assert step2["latency_ms"] == 115.5
    assert len(step2["citations"]) == 2
    crop_cit, det_cit = step2["citations"]
    assert crop_cit["type"] == "crop"
    assert (crop_cit["x0"], crop_cit["y0"], crop_cit["x1"], crop_cit["y1"]) == (400.0, 300.0, 800.0, 600.0)
    assert det_cit["type"] == "detection"
    assert det_cit["som_id"] == 1
    assert det_cit["label"] == "hanging traffic light"
    assert det_cit["score"] == 0.41
    assert (det_cit["x0"], det_cit["y0"], det_cit["x1"], det_cit["y1"]) == (410.0, 320.0, 450.0, 380.0)

    step3 = detail["steps"][3]
    assert step3["sandbox_code"] == "print(2)"
    assert step3["sandbox_stdout"] == "2\n"

    # SSE replay stream check
    sse_res = client.post(
        "/api/investigate/stream",
        json={"mode": "replay", "trace_id": "phase3_sample", "replay_delay_ms": 0},
    )
    assert sse_res.status_code == 200
    events = _parse_sse(sse_res.text)
    assert [name for name, _ in events] == ["meta", "step", "step", "step", "step", "done"]
    assert events[0][1]["image_url"] == f"/api/uploads/{image_name}"
    assert events[3][1]["citations"][1]["som_id"] == 1
    assert events[4][1]["sandbox_stdout"] == "2\n"
    assert events[5][1]["final_answer"] == "I count 2 traffic lights."
    assert events[5][1]["total_tokens"] == 1075
    assert events[5][1]["total_usd"] == 0.012345


def test_default_live_runner_forwards_params_and_reuses_expert_pool(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    import vision_sleuth.agent.state_machine as sm_mod
    import vision_sleuth.models as models_mod
    import vision_sleuth.providers as prov_mod
    from vision_sleuth.agent.trace import AgentMode, TraceRecord
    from vision_sleuth.server.app import create_default_live_runner

    img_path = tmp_path / "img.png"
    img_path.write_bytes(_make_png_bytes())

    created_pools: list[object] = []
    seen_calls: list[dict[str, Any]] = []

    class FakePool:
        def __init__(self) -> None:
            created_pools.append(self)

    class FakeProvider:
        def close(self) -> None:
            pass

    class FakeAgent:
        def __init__(self, *, provider: Any, mode: AgentMode, budget: Any, expert_pool: Any, step_callback: Any) -> None:
            seen_calls.append(
                {
                    "mode": mode,
                    "max_steps": budget.max_steps,
                    "pool": expert_pool,
                }
            )

        def run(self, *, image: Path, query: str) -> TraceRecord:
            return TraceRecord(
                image_name=image.name,
                image_sha256="0" * 64,
                image_width=64,
                image_height=48,
                query=query,
                mode=AgentMode.FULL,
                provider="custom_prov",
                model="custom_model",
                final_answer="ok",
                total_prompt_tokens=200,
                total_image_tokens=150,
                total_completion_tokens=25,
                total_estimated_usd=0.001,
            )

    seen_providers: list[tuple[str, str | None]] = []

    def fake_create_provider(*, provider: str, model: str | None = None) -> FakeProvider:
        seen_providers.append((provider, model))
        return FakeProvider()

    monkeypatch.setattr(models_mod, "ExpertPool", FakePool)
    monkeypatch.setattr(prov_mod, "create_provider", fake_create_provider)
    monkeypatch.setattr(prov_mod, "load_env_file", lambda *_a, **_kw: None)
    monkeypatch.setattr(sm_mod, "VisionSleuthAgent", FakeAgent)

    runner = create_default_live_runner()
    req = InvestigateRequest(
        mode="full",
        query="count",
        provider="custom_prov",
        model="custom_model",
        max_steps=7,
    )
    events1 = list(runner(req, img_path))
    events2 = list(runner(req, img_path))

    assert len(created_pools) == 1
    assert seen_calls[0]["pool"] is seen_calls[1]["pool"]
    assert seen_calls[0]["max_steps"] == 7
    assert seen_providers == [("custom_prov", "custom_model"), ("custom_prov", "custom_model")]
    done1 = events1[-1].data
    done2 = events2[-1].data
    assert done1["total_tokens"] == 225  # prompt (includes image) + completion, no double-count
    assert done2["total_tokens"] == 225


def test_upload_rejects_decompression_bomb(tmp_path: Path) -> None:
    app = create_app(traces_dir=tmp_path / "traces", uploads_dir=tmp_path / "uploads")
    client = TestClient(app)

    buf = io.BytesIO()
    Image.new("1", (14000, 14000), color=0).save(buf, format="PNG")
    bomb_bytes = buf.getvalue()

    res = client.post(
        "/api/upload",
        files={"file": ("bomb.png", bomb_bytes, "image/png")},
    )
    assert res.status_code == 413


def test_upload_rejects_extension_and_mime_spoofing(tmp_path: Path) -> None:
    app = create_app(traces_dir=tmp_path / "traces", uploads_dir=tmp_path / "uploads")
    client = TestClient(app)

    png_bytes = _make_png_bytes(width=32, height=32)

    spoof_ext = client.post(
        "/api/upload",
        files={"file": ("spoof.jpg", png_bytes, "image/jpeg")},
    )
    assert spoof_ext.status_code == 400

    spoof_mime = client.post(
        "/api/upload",
        files={"file": ("ok.png", png_bytes, "image/jpeg")},
    )
    assert spoof_mime.status_code == 400


def test_sync_live_runner_does_not_block_health(tmp_path: Path) -> None:
    import asyncio
    import time

    import httpx

    def slow_sync_runner(req: InvestigateRequest, _image_path: Path | None) -> Iterator[StreamEvent]:
        time.sleep(0.6)
        yield StreamEvent(event="done", data={"status": "completed", "final_answer": req.query})

    app = create_app(
        traces_dir=tmp_path / "traces",
        uploads_dir=tmp_path / "uploads",
        live_runner=slow_sync_runner,
    )

    async def _run() -> tuple[int, int, str, float]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            stream_task = asyncio.create_task(
                ac.post("/api/investigate/stream", json={"mode": "full", "query": "slow"})
            )
            await asyncio.sleep(0.05)
            t0 = time.perf_counter()
            health_res = await ac.get("/api/health")
            health_elapsed = time.perf_counter() - t0
            stream_res = await stream_task
            return (
                stream_res.status_code,
                health_res.status_code,
                health_res.json()["version"],
                health_elapsed,
            )

    stream_status, health_status, version, health_elapsed = asyncio.run(_run())
    assert stream_status == 200
    assert health_status == 200
    assert version == "1.0.4"
    assert health_elapsed < 0.35, f"Health endpoint blocked by sync runner: {health_elapsed:.3f}s"
