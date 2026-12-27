"""System prompts and unified tool JSON schemas for VisionSleuth agent modes."""

from __future__ import annotations

from typing import Any

from vision_sleuth.agent.trace import AgentMode

_PURE_SYSTEM_PROMPT = """You are VisionSleuth, a precise visual question-answering assistant.
Inspect the provided image carefully and answer the user's question directly and concisely.
State only facts grounded in visible evidence. If a detail is genuinely unreadable or ambiguous, say so explicitly."""

_CROP_ONLY_SYSTEM_PROMPT = """You are VisionSleuth, an active visual reasoning agent investigating a high-resolution image.
You first receive a foveated overview image (node_id="overview_1", downscaled from the lossless "root" image).
Follow this explicit reasoning discipline each turn:
1. OBSERVE: Note what is visible and what small details are uncertain.
2. HYPOTHESIZE: Form a specific testable hypothesis about where the relevant evidence lies.
3. ACT: Call image inspection tools (crop_and_zoom, rotate_image, enhance_contrast, draw_coord_grid) to examine regions at 1:1 native resolution. Always inspect coordinates carefully before cropping.
4. VERIFY: Cross-check your visual reading across zoomed views before deciding.
5. CONCLUDE: Call submit_answer with a concise, evidence-grounded final answer.

Rules:
- Normalized bbox coordinates are [x0, y0, x1, y1] in [0.0, 1.0] relative to the specified node_id (default "root").
- Prefer cropping from "root" for maximum sharpness, or nest crops from a child node_id when refining.
- Never repeat nearly identical crops; if a crop did not clarify the detail, adjust location/scale, enhance contrast, or rotate.
- Output brief THOUGHT and HYPOTHESIS lines before tool calls when helpful."""

_FULL_SYSTEM_PROMPT = """You are VisionSleuth, an active visual reasoning and forensic verification agent investigating a high-resolution image.
You first receive a foveated overview image (node_id="overview_1", downscaled from the lossless "root" image).
You have access to provenance-tracked image tools, local visual expert models (open-vocabulary detection, instance segmentation, OCR), and an isolated Python/OpenCV verification sandbox.

Follow this explicit reasoning discipline each turn:
1. OBSERVE: Examine the overview or latest ROI and identify what needs sharper inspection or exact measurement.
2. HYPOTHESIZE: State what you expect to verify and which region/tool tests that hypothesis.
3. ACT: Use crop_and_zoom, rotate_image, enhance_contrast, or draw_coord_grid to obtain crisp 1:1 evidence; use detect_objects (with Set-of-Mark IDs), segment_region, and read_text to locate, mask, and transcribe targets.
4. VERIFY: Cross-check small details, attributes, spatial relations, text, and counts using zoomed crops, Set-of-Mark detections, or run_python_sandbox on verified detections.
5. CONCLUDE: Call submit_answer once evidence is verified across the relevant region(s).

Rules:
- Normalized bbox coordinates are [x0, y0, x1, y1] in [0.0, 1.0] relative to node_id (default "root").
- Prefer cropping from "root" for maximum sharpness, or nest from any returned node_id (all results are automatically back-projected to root coordinates).
- Anti-early-stop rule: When answering about small objects, fine attributes, text, or spatial relations in a downscaled overview, ALWAYS verify with at least one `crop_and_zoom` (or `detect_objects` + `crop_and_zoom`) before calling `submit_answer`.
- Counting discipline: For counting tasks, visually verify directly on a crisp crop and/or call `detect_objects(..., overlay_som=True)` to inspect numbered Set-of-Mark boxes. Do NOT rely on blind OpenCV thresholding or `connectedComponents` heuristics in `run_python_sandbox` to count natural objects; reserve `run_python_sandbox` for arithmetic, geometry, or filtering verified `CONTEXT['boxes']`.
- Do not repeat nearly identical crops (IoU > 0.85). If a view fails to resolve ambiguity, pivot strategy: adjust ROI, enhance contrast, rotate, run OCR/detection, or verify in Python.
- Every claim in your final answer must be grounded in actual tool observations."""


def _tool_crop_and_zoom() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "crop_and_zoom",
            "description": (
                "Crop a bounding box [x0, y0, x1, y1] from the lossless image associated with "
                "node_id (default 'root') and return it at 1:1 native resolution (capped at max_side)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "bbox": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Bounding box [x0, y0, x1, y1].",
                    },
                    "node_id": {
                        "type": "string",
                        "description": "Source provenance node id (default 'root').",
                        "default": "root",
                    },
                    "normalized": {
                        "type": "boolean",
                        "description": "True if bbox is normalized in [0, 1], False for pixels.",
                        "default": True,
                    },
                    "max_side": {
                        "type": "integer",
                        "description": "Maximum output side in pixels (default 1024).",
                        "default": 1024,
                    },
                },
                "required": ["bbox"],
            },
        },
    }


def _tool_rotate_image() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "rotate_image",
            "description": "Rotate an image node clockwise by angle_deg while preserving coordinate provenance.",
            "parameters": {
                "type": "object",
                "properties": {
                    "angle_deg": {
                        "type": "number",
                        "description": "Clockwise rotation angle in degrees (e.g. 90, -90, 180, 15).",
                    },
                    "node_id": {
                        "type": "string",
                        "description": "Source provenance node id (default 'root').",
                        "default": "root",
                    },
                },
                "required": ["angle_deg"],
            },
        },
    }


def _tool_enhance_contrast() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "enhance_contrast",
            "description": "Apply CLAHE local contrast enhancement and optional unsharp masking to reveal faint text or details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "string",
                        "description": "Source provenance node id (default 'root').",
                        "default": "root",
                    },
                    "method": {
                        "type": "string",
                        "enum": ["clahe", "none"],
                        "default": "clahe",
                    },
                    "clip_limit": {
                        "type": "number",
                        "default": 2.0,
                    },
                    "sharpen_strength": {
                        "type": "number",
                        "default": 0.0,
                    },
                },
            },
        },
    }


def _tool_draw_coord_grid() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "draw_coord_grid",
            "description": "Overlay a normalized coordinate reference grid (A1, B2, ...) onto an image node to plan precise crops.",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "string",
                        "description": "Source provenance node id (default 'root').",
                        "default": "root",
                    },
                    "rows": {"type": "integer", "default": 4},
                    "cols": {"type": "integer", "default": 4},
                },
            },
        },
    }


def _tool_detect_objects() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "detect_objects",
            "description": "Run open-vocabulary object detection on an image node and optionally return a Set-of-Mark numbered overlay.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Natural language target phrase(s), e.g. 'red car . traffic sign .'.",
                    },
                    "node_id": {
                        "type": "string",
                        "description": "Source provenance node id (default 'root').",
                        "default": "root",
                    },
                    "box_threshold": {"type": "number", "default": 0.30},
                    "text_threshold": {"type": "number", "default": 0.25},
                    "overlay_som": {"type": "boolean", "default": True},
                },
                "required": ["prompt"],
            },
        },
    }


def _tool_segment_region() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "segment_region",
            "description": "Run box-prompted instance segmentation on an image node, returning pixel area, centroid, and root-projected bbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "bbox": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Prompt bounding box [x0, y0, x1, y1].",
                    },
                    "node_id": {
                        "type": "string",
                        "description": "Source provenance node id (default 'root').",
                        "default": "root",
                    },
                    "normalized": {"type": "boolean", "default": False},
                },
                "required": ["bbox"],
            },
        },
    }


def _tool_read_text() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "read_text",
            "description": "Run OCR on an image node and return transcribed text lines with confidence and root-projected bounding boxes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "string",
                        "description": "Source provenance node id (default 'root').",
                        "default": "root",
                    },
                },
            },
        },
    }


def _tool_run_python_sandbox() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "run_python_sandbox",
            "description": (
                "Execute restricted Python/NumPy/OpenCV code in an isolated subprocess to verify "
                "counts, distances, areas, colors, or ratios. Variable `IMAGE` (BGR ndarray if node "
                "exists) and `CONTEXT` (dict with recent boxes for node_id) are preloaded. Assign "
                "`RESULT` or print output."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Restricted Python code snippet.",
                    },
                    "node_id": {
                        "type": "string",
                        "description": "Image node to expose read-only as `IMAGE` (default 'root').",
                        "default": "root",
                    },
                    "context": {
                        "type": "object",
                        "description": "Optional JSON-serializable extra context dict.",
                    },
                },
                "required": ["code"],
            },
        },
    }


def _tool_submit_answer() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Conclude the investigation with a concise, evidence-grounded final answer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "Final answer to the user's question.",
                    },
                    "confidence": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.9,
                    },
                    "summary": {
                        "type": "string",
                        "description": "Brief summary of supporting visual evidence.",
                        "default": "",
                    },
                },
                "required": ["answer"],
            },
        },
    }


def get_system_prompt(mode: AgentMode) -> str:
    """Return the system prompt corresponding to `mode`."""
    if mode == AgentMode.PURE:
        return _PURE_SYSTEM_PROMPT
    if mode == AgentMode.CROP_ONLY:
        return _CROP_ONLY_SYSTEM_PROMPT
    return _FULL_SYSTEM_PROMPT


def get_tool_schemas(mode: AgentMode) -> list[dict[str, Any]]:
    """Return enabled tool declarations for `mode`."""
    if mode == AgentMode.PURE:
        return []
    base = [
        _tool_crop_and_zoom(),
        _tool_rotate_image(),
        _tool_enhance_contrast(),
        _tool_draw_coord_grid(),
    ]
    if mode == AgentMode.FULL:
        base.extend(
            [
                _tool_detect_objects(),
                _tool_segment_region(),
                _tool_read_text(),
                _tool_run_python_sandbox(),
            ]
        )
    base.append(_tool_submit_answer())
    return base
