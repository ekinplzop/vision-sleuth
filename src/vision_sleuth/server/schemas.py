"""Pydantic v2 schemas for the Visual Detective Workbench API."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

InvestigateMode = Literal["pure", "crop_only", "full", "replay"]
StreamEventType = Literal["meta", "step", "done", "error"]


class VRAMSnapshot(BaseModel):
    """Snapshot of local GPU/VRAM telemetry with safe CPU fallback."""

    available: bool = False
    device_name: str | None = None
    allocated_gb: float = Field(default=0.0, ge=0.0)
    reserved_gb: float = Field(default=0.0, ge=0.0)
    peak_allocated_gb: float = Field(default=0.0, ge=0.0)
    total_gb: float = Field(default=0.0, ge=0.0)


class HealthResponse(BaseModel):
    """Response payload for ``GET /api/health``."""

    status: Literal["ok"] = "ok"
    version: str
    cuda_available: bool
    vram: VRAMSnapshot


class TraceSummary(BaseModel):
    """Compact summary entry for offline Trace JSON listings."""

    trace_id: str
    title: str
    query: str
    mode: str | None = None
    provider: str | None = None
    model: str | None = None
    step_count: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    total_usd: float = Field(default=0.0, ge=0.0)
    final_answer: str | None = None
    image_url: str | None = None
    image_width: int | None = None
    image_height: int | None = None
    created_at: str | None = None
    filename: str | None = None


class UploadResponse(BaseModel):
    """Response payload for ``POST /api/upload``."""

    file_id: str
    filename: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    size_bytes: int = Field(gt=0)
    content_type: str
    image_url: str


class InvestigateRequest(BaseModel):
    """Request payload for ``POST /api/investigate/stream``."""

    mode: InvestigateMode = "replay"
    query: str = ""
    trace_id: str | None = None
    file_id: str | None = None
    provider: str | None = None
    model: str | None = None
    max_steps: int = Field(default=12, ge=1, le=50)
    replay_delay_ms: int = Field(default=0, ge=0, le=5000)


class StreamEvent(BaseModel):
    """Structured Server-Sent Event frame."""

    event: StreamEventType
    data: dict[str, Any] = Field(default_factory=dict)

    def to_sse(self) -> str:
        """Serialize as a valid SSE wire frame."""
        payload = json.dumps(self.data, ensure_ascii=False, separators=(",", ":"))
        return f"event: {self.event}\ndata: {payload}\n\n"
