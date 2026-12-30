"""FastAPI + SSE backend for the VisionSleuth Visual Detective Workbench."""

from __future__ import annotations

import asyncio
import inspect
import io
import mimetypes
import os
import uuid
import warnings
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from vision_sleuth import __version__
from vision_sleuth.server.replay import (
    TraceStore,
    _normalize_step,
    iter_replay_events,
    resolve_safe_child,
    validate_safe_id,
)
from vision_sleuth.server.schemas import (
    HealthResponse,
    InvestigateRequest,
    StreamEvent,
    TraceSummary,
    UploadResponse,
    VRAMSnapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB
MAX_UPLOAD_PIXELS = 100_000_000  # 100 MP cap (blocks Pillow decompression bombs)
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
EXT_TO_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".gif": "image/gif",
}
PIL_FORMAT_TO_EXTS: dict[str, set[str]] = {
    "PNG": {".png"},
    "JPEG": {".jpg", ".jpeg"},
    "WEBP": {".webp"},
    "BMP": {".bmp"},
    "TIFF": {".tif", ".tiff"},
    "GIF": {".gif"},
}
PIL_FORMAT_TO_MIMES: dict[str, set[str]] = {
    "PNG": {"image/png"},
    "JPEG": {"image/jpeg", "image/jpg"},
    "WEBP": {"image/webp"},
    "BMP": {"image/bmp", "image/x-ms-bmp"},
    "TIFF": {"image/tiff"},
    "GIF": {"image/gif"},
}
_SYNC_STREAM_STOP = object()


def _next_sync_item(it: Iterator[Any]) -> Any:
    try:
        return next(it)
    except StopIteration:
        return _SYNC_STREAM_STOP

LiveRunner = Callable[
    [InvestigateRequest, Path | None],
    AsyncIterator[StreamEvent | dict[str, Any]] | Iterator[StreamEvent | dict[str, Any]],
]


def _get_vram_snapshot() -> VRAMSnapshot:
    """Return local CUDA VRAM telemetry, falling back safely on CPU hosts."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return VRAMSnapshot(available=False)

    try:
        if not torch.cuda.is_available():
            return VRAMSnapshot(available=False)
        props = torch.cuda.get_device_properties(0)
        gib = float(1024**3)
        return VRAMSnapshot(
            available=True,
            device_name=str(props.name),
            allocated_gb=round(torch.cuda.memory_allocated(0) / gib, 3),
            reserved_gb=round(torch.cuda.memory_reserved(0) / gib, 3),
            peak_allocated_gb=round(torch.cuda.max_memory_allocated(0) / gib, 3),
            total_gb=round(props.total_memory / gib, 3),
        )
    except Exception:  # noqa: BLE001
        return VRAMSnapshot(available=False)


def _coerce_stream_event(item: StreamEvent | dict[str, Any]) -> StreamEvent:
    if isinstance(item, StreamEvent):
        return item
    if isinstance(item, dict) and "event" in item:
        data = item.get("data")
        return StreamEvent(
            event=item["event"],
            data=data if isinstance(data, dict) else {"value": data},
        )
    raise ValueError("Live runner yielded an invalid event object.")


def _default_path(env_var: str, fallback: Path) -> Path:
    raw = os.environ.get(env_var)
    return Path(raw) if raw else fallback


def create_app(
    traces_dir: Path | str | None = None,
    uploads_dir: Path | str | None = None,
    web_dir: Path | str | None = None,
    live_runner: LiveRunner | None = None,
) -> FastAPI:
    """Create and configure the Visual Detective Workbench FastAPI app."""
    resolved_traces = (
        Path(traces_dir)
        if traces_dir is not None
        else _default_path("VISION_SLEUTH_TRACES_DIR", REPO_ROOT / "traces")
    )
    resolved_uploads = (
        Path(uploads_dir)
        if uploads_dir is not None
        else _default_path("VISION_SLEUTH_UPLOADS_DIR", REPO_ROOT / "uploads")
    )
    resolved_web = (
        Path(web_dir)
        if web_dir is not None
        else _default_path("VISION_SLEUTH_WEB_DIR", REPO_ROOT / "web")
    )

    store = TraceStore(resolved_traces, uploads_dir=resolved_uploads)

    application = FastAPI(
        title="VisionSleuth Visual Detective Workbench",
        version=__version__,
    )
    application.state.traces_dir = resolved_traces
    application.state.uploads_dir = resolved_uploads
    application.state.web_dir = resolved_web
    application.state.live_runner = live_runner

    @application.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        vram = _get_vram_snapshot()
        return HealthResponse(
            status="ok",
            version=__version__,
            cuda_available=vram.available,
            vram=vram,
        )

    @application.get("/api/traces", response_model=list[TraceSummary])
    async def list_traces() -> list[TraceSummary]:
        return store.list_summaries()

    @application.get("/api/traces/{trace_id:path}")
    async def get_trace(trace_id: str) -> dict[str, Any]:
        try:
            validate_safe_id(trace_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            return store.load_trace(trace_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.get("/api/uploads/{file_id:path}")
    async def get_upload(file_id: str) -> FileResponse:
        try:
            target = resolve_safe_child(resolved_uploads, file_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Upload not found: {file_id}")
        media_type = EXT_TO_MIME.get(target.suffix.lower()) or mimetypes.guess_type(target.name)[0]
        return FileResponse(target, media_type=media_type or "application/octet-stream")

    @application.post("/api/upload", response_model=UploadResponse)
    async def upload_image(file: UploadFile = File(...)) -> UploadResponse:  # noqa: B008
        original_name = Path(file.filename or "upload.png").name
        ext = Path(original_name).suffix.lower()
        content_type = (file.content_type or "").lower().split(";", 1)[0].strip()

        if content_type and not content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Only image/* uploads are allowed.")
        if ext not in ALLOWED_IMAGE_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported image extension '{ext or '(none)'}'.",
            )

        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded image exceeds 50 MiB limit.")

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw)) as img:
                    width, height = img.size
                    detected_format = (img.format or "").upper()
                    if width <= 0 or height <= 0:
                        raise HTTPException(status_code=400, detail="Invalid image dimensions.")
                    if width * height > MAX_UPLOAD_PIXELS:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Uploaded image exceeds maximum pixel limit ({MAX_UPLOAD_PIXELS:,} pixels).",
                        )
                    img.verify()
        except Image.DecompressionBombError as exc:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded image exceeds maximum pixel limit ({MAX_UPLOAD_PIXELS:,} pixels).",
            ) from exc
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

        if detected_format not in PIL_FORMAT_TO_EXTS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported detected image format '{detected_format or 'unknown'}'.",
            )
        if ext not in PIL_FORMAT_TO_EXTS[detected_format]:
            raise HTTPException(
                status_code=400,
                detail=f"File extension '{ext}' does not match detected image format '{detected_format}'.",
            )
        if content_type and content_type not in PIL_FORMAT_TO_MIMES[detected_format]:
            raise HTTPException(
                status_code=400,
                detail=f"Content-Type '{content_type}' does not match detected image format '{detected_format}'.",
            )

        resolved_uploads.mkdir(parents=True, exist_ok=True)
        stored_name = f"{uuid.uuid4().hex}{ext}"
        target = resolve_safe_child(resolved_uploads, stored_name)
        target.write_bytes(raw)

        resolved_ct = EXT_TO_MIME.get(ext, content_type or "image/png")
        return UploadResponse(
            file_id=stored_name,
            filename=original_name,
            width=width,
            height=height,
            size_bytes=len(raw),
            content_type=resolved_ct,
            image_url=f"/api/uploads/{stored_name}",
        )

    @application.post("/api/investigate/stream")
    async def investigate_stream(request: InvestigateRequest) -> StreamingResponse:
        sse_headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }

        if request.mode == "replay":
            if not request.trace_id:
                raise HTTPException(
                    status_code=400,
                    detail="trace_id is required when mode='replay'.",
                )
            try:
                validate_safe_id(request.trace_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            try:
                trace = store.load_trace(request.trace_id)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

            async def _replay_gen() -> AsyncIterator[str]:
                async for event in iter_replay_events(
                    trace,
                    trace_id=request.trace_id,
                    delay_ms=request.replay_delay_ms,
                ):
                    yield event.to_sse()

            return StreamingResponse(_replay_gen(), media_type="text/event-stream", headers=sse_headers)

        image_path: Path | None = None
        if request.file_id:
            try:
                candidate = resolve_safe_child(resolved_uploads, request.file_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not candidate.is_file():
                raise HTTPException(status_code=404, detail=f"Upload not found: {request.file_id}")
            image_path = candidate

        runner = application.state.live_runner

        async def _live_gen() -> AsyncIterator[str]:
            if runner is None:
                yield StreamEvent(
                    event="error",
                    data={
                        "code": "live_runner_unavailable",
                        "message": (
                            f"Live mode '{request.mode}' requires a configured Phase 3 runner. "
                            "Select 'Replay' mode to inspect offline Trace JSON files."
                        ),
                    },
                ).to_sse()
                return

            try:
                if inspect.isasyncgenfunction(runner):
                    stream = runner(request, image_path)
                else:
                    stream = await asyncio.to_thread(runner, request, image_path)

                if inspect.isasyncgen(stream) or hasattr(stream, "__aiter__"):
                    async for raw_event in stream:
                        yield _coerce_stream_event(raw_event).to_sse()
                else:
                    sync_iter = iter(stream)
                    while True:
                        raw_event = await asyncio.to_thread(_next_sync_item, sync_iter)
                        if raw_event is _SYNC_STREAM_STOP:
                            break
                        yield _coerce_stream_event(raw_event).to_sse()
            except Exception as exc:  # noqa: BLE001
                yield StreamEvent(
                    event="error",
                    data={
                        "code": "live_runner_error",
                        "message": str(exc),
                    },
                ).to_sse()

        return StreamingResponse(_live_gen(), media_type="text/event-stream", headers=sse_headers)

    if resolved_web.is_dir():
        index_file = resolved_web / "index.html"
        if index_file.is_file():

            @application.get("/", include_in_schema=False)
            async def serve_index() -> FileResponse:
                return FileResponse(index_file, media_type="text/html")

        application.mount("/", StaticFiles(directory=str(resolved_web), html=True), name="web")

    return application


def create_default_live_runner() -> LiveRunner:
    """Build a default live SSE runner wired to Phase 3 VisionSleuthAgent + lazy Phase 2 ExpertPool."""
    from queue import Queue
    from threading import Lock, Thread

    pool_lock = Lock()
    shared_pool: dict[str, Any] = {"instance": None}

    def _get_shared_expert_pool() -> Any:
        from vision_sleuth.models import ExpertPool

        with pool_lock:
            if shared_pool["instance"] is None:
                shared_pool["instance"] = ExpertPool()
            return shared_pool["instance"]

    def _runner(request: InvestigateRequest, image_path: Path | None) -> Iterator[StreamEvent]:
        if image_path is None:
            yield StreamEvent(
                event="error",
                data={"code": "missing_image", "message": "Upload an image before running live mode."},
            )
            return

        from vision_sleuth.agent.state_machine import VisionSleuthAgent
        from vision_sleuth.agent.trace import AgentBudget, AgentMode, TraceStep
        from vision_sleuth.providers import create_provider, load_env_file

        load_env_file(REPO_ROOT / ".env")
        provider_name = request.provider or os.environ.get("VISION_SLEUTH_PROVIDER", "gemini")
        model_name = request.model or os.environ.get("VISION_SLEUTH_MODEL") or None
        try:
            provider = create_provider(provider=provider_name, model=model_name)
        except Exception as exc:  # noqa: BLE001
            yield StreamEvent(
                event="error",
                data={
                    "code": "provider_config_error",
                    "message": (
                        f"Failed to initialize provider '{provider_name}': {exc}. "
                        "Configure API keys in .env or select Replay mode."
                    ),
                },
            )
            return

        mode_val = request.mode if request.mode in {"pure", "crop_only", "full"} else "full"
        mode = AgentMode(mode_val)
        expert_pool = _get_shared_expert_pool() if mode == AgentMode.FULL else None
        event_queue: Queue[StreamEvent | None] = Queue()

        def _on_step(step: TraceStep) -> None:
            event_queue.put(
                StreamEvent(
                    event="step",
                    data=_normalize_step(step.model_dump(mode="json"), index=step.step_index),
                )
            )

        yield StreamEvent(
            event="meta",
            data={
                "mode": mode.value,
                "provider": provider_name,
                "model": model_name,
                "max_steps": request.max_steps,
                "query": request.query,
                "image": image_path.name,
            },
        )

        outcome: dict[str, Any] = {}

        def _worker() -> None:
            try:
                agent = VisionSleuthAgent(
                    provider=provider,
                    mode=mode,
                    budget=AgentBudget(max_steps=request.max_steps),
                    expert_pool=expert_pool,
                    step_callback=_on_step,
                )
                trace = agent.run(image=image_path, query=request.query)
                outcome["trace"] = trace
            except Exception as exc:  # noqa: BLE001
                outcome["error"] = str(exc)
            finally:
                provider.close()
                event_queue.put(None)

        thread = Thread(target=_worker, daemon=True)
        thread.start()
        while True:
            item = event_queue.get()
            if item is None:
                break
            yield item
        thread.join(timeout=5.0)

        if "error" in outcome:
            yield StreamEvent(
                event="error",
                data={"code": "live_runner_error", "message": outcome["error"]},
            )
            return

        trace = outcome["trace"]
        input_tokens = (
            trace.total_prompt_tokens if trace.total_prompt_tokens > 0 else trace.total_image_tokens
        )
        yield StreamEvent(
            event="done",
            data={
                "status": "completed",
                "stop_reason": trace.stop_reason,
                "final_answer": trace.final_answer,
                "total_steps": trace.total_steps,
                "total_tokens": input_tokens + trace.total_completion_tokens,
                "total_usd": trace.total_estimated_usd,
            },
        )

    return _runner


app = create_app(live_runner=create_default_live_runner())
