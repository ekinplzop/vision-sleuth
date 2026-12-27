"""Active visual reasoning state machine, guards, prompts, and trace schema."""

from __future__ import annotations

from vision_sleuth.agent.loop_guard import GuardDecision, LoopGuard, bbox_iou
from vision_sleuth.agent.parser import (
    extract_json_object,
    extract_thought_and_hypothesis,
    parse_json_lenient,
    parse_tool_calls_from_response,
    repair_json_text,
    strip_code_fences,
)
from vision_sleuth.agent.prompts import get_system_prompt, get_tool_schemas
from vision_sleuth.agent.state_machine import (
    StepCallback,
    VisionSleuthAgent,
    render_annotated_evidence,
)
from vision_sleuth.agent.trace import (
    AgentBudget,
    AgentMode,
    AgentPhase,
    GroundedCitation,
    ToolExecutionRecord,
    TraceRecord,
    TraceStep,
)

__all__ = [
    "AgentBudget",
    "AgentMode",
    "AgentPhase",
    "GroundedCitation",
    "GuardDecision",
    "LoopGuard",
    "StepCallback",
    "ToolExecutionRecord",
    "TraceRecord",
    "TraceStep",
    "VisionSleuthAgent",
    "bbox_iou",
    "extract_json_object",
    "extract_thought_and_hypothesis",
    "get_system_prompt",
    "get_tool_schemas",
    "parse_json_lenient",
    "parse_tool_calls_from_response",
    "render_annotated_evidence",
    "repair_json_text",
    "strip_code_fences",
]
