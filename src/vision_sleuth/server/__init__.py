"""FastAPI + SSE workbench backend (Phase 6)."""

from vision_sleuth.server.app import LiveRunner, app, create_app
from vision_sleuth.server.replay import (
    TraceStore,
    iter_replay_events,
    normalize_trace,
    resolve_safe_child,
    summarize_trace,
    validate_safe_id,
)
from vision_sleuth.server.schemas import (
    HealthResponse,
    InvestigateMode,
    InvestigateRequest,
    StreamEvent,
    TraceSummary,
    UploadResponse,
    VRAMSnapshot,
)

__all__ = [
    "HealthResponse",
    "InvestigateMode",
    "InvestigateRequest",
    "LiveRunner",
    "StreamEvent",
    "TraceStore",
    "TraceSummary",
    "UploadResponse",
    "VRAMSnapshot",
    "app",
    "create_app",
    "iter_replay_events",
    "normalize_trace",
    "resolve_safe_child",
    "summarize_trace",
    "validate_safe_id",
]
