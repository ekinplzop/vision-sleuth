"""Strong Pydantic schema for auditable VisionSleuth reasoning traces."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from vision_sleuth.core.types import BBox


class AgentMode(StrEnum):
    """Ablation and runtime mode controlling which visual tools are enabled."""

    PURE = "pure"
    CROP_ONLY = "crop_only"
    FULL = "full"


class AgentPhase(StrEnum):
    """Explicit state-machine phases for active visual reasoning."""

    OBSERVE = "OBSERVE"
    HYPOTHESIZE = "HYPOTHESIZE"
    ACT = "ACT"
    VERIFY = "VERIFY"
    CONCLUDE = "CONCLUDE"


class AgentBudget(BaseModel):
    """Hard execution limits and loop-guard thresholds."""

    max_steps: int = Field(default=12, ge=1)
    max_usd: float = Field(default=0.50, ge=0.0)
    max_wall_time_s: float = Field(default=180.0, gt=0.0)
    max_consecutive_errors: int = Field(default=3, ge=1)
    stagnation_iou_threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    max_json_retries: int = Field(default=2, ge=0)


class GroundedCitation(BaseModel):
    """Evidence region projected deterministically back onto the root image frame."""

    citation_id: str
    label: str
    source_node_id: str
    source_bbox: BBox | None = None
    root_bbox: BBox
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    kind: str = "detection"
    mask_area_px: int | None = None
    root_polygon: list[tuple[float, float]] | None = None
    text: str | None = None
    step_index: int | None = None


class ToolExecutionRecord(BaseModel):
    """Single tool execution entry recorded inside a `TraceStep`."""

    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    result_summary: str = ""
    error: str | None = None
    output_node_id: str | None = None
    root_bboxes: list[BBox] = Field(default_factory=list)
    mask_count: int = 0
    mask_areas_px: list[int] = Field(default_factory=list)
    sandbox_code: str | None = None
    sandbox_stdout: str | None = None
    sandbox_result: Any = None
    latency_ms: float = 0.0
    cache_hit: bool | None = None


class TraceStep(BaseModel):
    """Single turn of the active visual reasoning state machine."""

    step_index: int
    phase: AgentPhase
    thought: str = ""
    hypothesis: str = ""
    tool_executions: list[ToolExecutionRecord] = Field(default_factory=list)
    provenance_node_ids: list[str] = Field(default_factory=list)
    citations: list[GroundedCitation] = Field(default_factory=list)
    prompt_tokens: int = 0
    image_tokens: int = 0
    completion_tokens: int = 0
    estimated_usd: float = 0.0
    latency_ms: float = 0.0
    guard_event: str | None = None
    raw_tool_calls_json: str = "[]"


class TraceRecord(BaseModel):
    """Complete, serializable audit record for one VisionSleuth investigation."""

    trace_id: str = Field(default_factory=lambda: uuid4().hex[:16])
    schema_version: str = "1.0"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    image_name: str
    image_sha256: str
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    query: str
    mode: AgentMode
    provider: str
    model: str
    final_answer: str = ""
    stop_reason: str = "concluded"
    budget: AgentBudget = Field(default_factory=AgentBudget)
    steps: list[TraceStep] = Field(default_factory=list)
    citations: list[GroundedCitation] = Field(default_factory=list)
    provenance_tree: dict[str, Any] = Field(default_factory=dict)
    total_steps: int = 0
    total_prompt_tokens: int = 0
    total_image_tokens: int = 0
    total_completion_tokens: int = 0
    total_estimated_usd: float = 0.0
    total_latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)

    def recompute_totals(self) -> None:
        """Recompute summary token, cost, latency, and step counters from `steps`."""
        self.total_steps = len(self.steps)
        self.total_prompt_tokens = sum(s.prompt_tokens for s in self.steps)
        self.total_image_tokens = sum(s.image_tokens for s in self.steps)
        self.total_completion_tokens = sum(s.completion_tokens for s in self.steps)
        self.total_estimated_usd = round(sum(s.estimated_usd for s in self.steps), 8)
        self.total_latency_ms = round(sum(s.latency_ms for s in self.steps), 3)

    def save_json(self, path: str | Path) -> Path:
        """Write trace JSON to disk, creating parent directories as needed."""
        self.recompute_totals()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump(mode="json")
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> TraceRecord:
        """Load and validate a `TraceRecord` from JSON on disk."""
        raw = Path(path).read_text(encoding="utf-8")
        return cls.model_validate_json(raw)
