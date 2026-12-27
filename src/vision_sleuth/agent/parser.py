"""Robust tool-call and JSON parsing with malformed JSON auto-repair."""

from __future__ import annotations

import json
import re
from typing import Any

from vision_sleuth.providers.base import ModelResponse, ToolCall

_CODE_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*([\s\S]*?)```")
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_UNQUOTED_KEY_RE = re.compile(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:')
_THOUGHT_RE = re.compile(
    r"(?:^|\n)\s*THOUGHT\s*:\s*([\s\S]*?)(?=(?:\n\s*HYPOTHESIS\s*:|\Z))",
    re.IGNORECASE,
)
_HYPOTHESIS_RE = re.compile(
    r"(?:^|\n)\s*HYPOTHESIS\s*:\s*([\s\S]*?)(?=(?:\n\s*(?:ACTION|TOOL|ACT|VERIFY|CONCLUDE)\s*:|\Z))",
    re.IGNORECASE,
)


def strip_code_fences(text: str) -> str:
    """Extract inner content from markdown code fences when present."""
    match = _CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def extract_json_object(text: str) -> str | None:
    """Extract the first balanced JSON object or array substring from `text`."""
    for start_idx, ch in enumerate(text):
        if ch not in "{[":
            continue
        stack = ["}" if ch == "{" else "]"]
        in_string = False
        escaped = False
        for end_idx in range(start_idx + 1, len(text)):
            cur = text[end_idx]
            if in_string:
                if escaped:
                    escaped = False
                elif cur == "\\":
                    escaped = True
                elif cur == '"':
                    in_string = False
                continue
            if cur == '"':
                in_string = True
            elif cur == "{":
                stack.append("}")
            elif cur == "[":
                stack.append("]")
            elif cur in "}]":
                if not stack or cur != stack[-1]:
                    break
                stack.pop()
                if not stack:
                    return text[start_idx : end_idx + 1]
    return None


def _strip_line_comments(text: str) -> str:
    """Remove `// ...` comments outside quoted JSON strings."""
    out: list[str] = []
    in_string = False
    escaped = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _auto_close_brackets(text: str) -> str:
    """Append missing closing braces/brackets for truncated JSON payloads."""
    stack: list[str] = []
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in "}]" and stack and ch == stack[-1]:
            stack.pop()
    if in_string:
        text += '"'
    return text + "".join(reversed(stack))


def repair_json_text(text: str) -> str:
    """Best-effort repair for common LLM-emitted malformed JSON."""
    cleaned = strip_code_fences(text)
    cleaned = (
        cleaned.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    cleaned = _strip_line_comments(cleaned)
    extracted = extract_json_object(cleaned)
    if extracted is not None:
        cleaned = extracted
    cleaned = _TRAILING_COMMA_RE.sub(r"\1", cleaned)
    cleaned = _UNQUOTED_KEY_RE.sub(r'\1"\2":', cleaned)
    cleaned = _auto_close_brackets(cleaned)
    cleaned = _TRAILING_COMMA_RE.sub(r"\1", cleaned)
    return cleaned.strip()


def parse_json_lenient(text: str) -> tuple[Any | None, bool]:
    """Parse JSON strictly first, then retry with `repair_json_text`.

    Returns `(parsed_value, was_repaired)`.
    """
    stripped = text.strip()
    if not stripped:
        return None, False
    try:
        return json.loads(stripped), False
    except json.JSONDecodeError:
        pass

    repaired = repair_json_text(stripped)
    try:
        return json.loads(repaired), True
    except json.JSONDecodeError:
        pass

    # Fallback: single-quoted JSON objects commonly emitted by smaller models.
    if "'" in repaired and '"' not in repaired:
        swapped = repaired.replace("'", '"')
        try:
            return json.loads(swapped), True
        except json.JSONDecodeError:
            pass

    return None, False


def _coerce_tool_call_dict(obj: dict[str, Any], fallback_id: str) -> ToolCall | None:
    name = obj.get("name") or obj.get("tool") or obj.get("function")
    if isinstance(name, dict):
        args_raw = name.get("arguments", {})
        fn_name = str(name.get("name", "")).strip()
    else:
        args_raw = obj.get("arguments", obj.get("args", obj.get("parameters", {})))
        fn_name = str(name or "").strip()

    if not fn_name:
        return None

    if isinstance(args_raw, dict):
        return ToolCall(
            id=str(obj.get("id") or fallback_id),
            name=fn_name,
            arguments=args_raw,
            raw_arguments=json.dumps(args_raw, ensure_ascii=False),
        )
    if isinstance(args_raw, str):
        parsed, _ = parse_json_lenient(args_raw)
        if isinstance(parsed, dict):
            return ToolCall(
                id=str(obj.get("id") or fallback_id),
                name=fn_name,
                arguments=parsed,
                raw_arguments=args_raw,
            )
    return None


def parse_tool_calls_from_response(
    response: ModelResponse,
) -> tuple[list[ToolCall], list[str], bool]:
    """Normalize and auto-repair tool calls from a `ModelResponse`.

    Returns `(valid_calls, error_messages, any_repaired)`.
    """
    valid: list[ToolCall] = []
    errors: list[str] = []
    any_repaired = False

    if response.tool_calls:
        for idx, tc in enumerate(response.tool_calls):
            if not tc.name:
                errors.append(f"Tool call #{idx + 1} is missing a tool name.")
                continue
            raw_args = tc.raw_arguments
            if raw_args is not None and raw_args.strip():
                try:
                    strict_obj = json.loads(raw_args)
                    if isinstance(strict_obj, dict):
                        valid.append(
                            ToolCall(
                                id=tc.id,
                                name=tc.name,
                                arguments=strict_obj,
                                raw_arguments=raw_args,
                            )
                        )
                        continue
                except json.JSONDecodeError:
                    repaired_obj, was_repaired = parse_json_lenient(raw_args)
                    if isinstance(repaired_obj, dict):
                        any_repaired = any_repaired or was_repaired
                        valid.append(
                            ToolCall(
                                id=tc.id,
                                name=tc.name,
                                arguments=repaired_obj,
                                raw_arguments=raw_args,
                            )
                        )
                        continue
                    errors.append(
                        f"Malformed JSON arguments for tool '{tc.name}': {raw_args[:200]}"
                    )
                    continue
            valid.append(tc)
        return valid, errors, any_repaired

    # Fallback: detect JSON tool-call envelopes emitted inside plain text content.
    content = response.content.strip()
    if content and ("{" in content or "```" in content):
        parsed, was_repaired = parse_json_lenient(content)
        if isinstance(parsed, dict):
            if "tool_calls" in parsed and isinstance(parsed["tool_calls"], list):
                for idx, entry in enumerate(parsed["tool_calls"]):
                    if isinstance(entry, dict):
                        coerced = _coerce_tool_call_dict(entry, f"text_call_{idx + 1}")
                        if coerced is not None:
                            valid.append(coerced)
                if valid:
                    return valid, errors, was_repaired
            elif any(k in parsed for k in ("tool", "name", "function")) and any(
                k in parsed for k in ("arguments", "args", "parameters", "function")
            ):
                coerced = _coerce_tool_call_dict(parsed, "text_call_1")
                if coerced is not None:
                    return [coerced], errors, was_repaired

        # Flag clearly broken JSON tool-call attempts so the agent can retry cleanly.
        if (
            '"tool"' in content
            or '"arguments"' in content
            or "```json" in content.lower()
            or ('"name"' in content and "{" in content)
        ):
            errors.append(f"Unparseable JSON tool call in assistant content: {content[:200]}")

    return valid, errors, any_repaired


def extract_thought_and_hypothesis(text: str) -> tuple[str, str]:
    """Split optional `THOUGHT:` / `HYPOTHESIS:` sections from assistant text."""
    cleaned = text.strip()
    if not cleaned:
        return "", ""
    t_match = _THOUGHT_RE.search(cleaned)
    h_match = _HYPOTHESIS_RE.search(cleaned)
    if t_match or h_match:
        thought = t_match.group(1).strip() if t_match else ""
        hypothesis = h_match.group(1).strip() if h_match else ""
        return thought, hypothesis
    return cleaned, ""
