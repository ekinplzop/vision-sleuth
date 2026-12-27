"""Pure httpx REST adapter for Google Gemini `generateContent` API."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from vision_sleuth.providers.base import (
    ModelResponse,
    ToolCall,
    VLMProvider,
    count_message_image_tokens,
    parse_data_url,
)
from vision_sleuth.providers.pricing import estimate_cost_usd

_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_UNSUPPORTED_SCHEMA_KEYS = frozenset({"additionalProperties", "$schema", "title"})


def _sanitize_schema(schema: Any) -> Any:
    if isinstance(schema, list):
        return [_sanitize_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    cleaned: dict[str, Any] = {}
    for key, val in schema.items():
        if key in _UNSUPPORTED_SCHEMA_KEYS:
            continue
        cleaned[key] = _sanitize_schema(val)
    return cleaned


def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    declarations: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function", tool)
        decl: dict[str, Any] = {
            "name": str(fn["name"]),
            "description": str(fn.get("description", "")),
        }
        params = fn.get("parameters")
        if params:
            decl["parameters"] = _sanitize_schema(params)
        declarations.append(decl)
    return [{"functionDeclarations": declarations}] if declarations else []


def _convert_content_parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"text": content}] if content else []
    if not isinstance(content, list):
        return []
    parts: list[dict[str, Any]] = []
    for item in content:
        if not isinstance(item, dict):
            parts.append({"text": str(item)})
            continue
        ptype = item.get("type")
        if ptype == "text":
            text = str(item.get("text", ""))
            if text:
                parts.append({"text": text})
        elif ptype == "image_base64":
            parts.append(
                {
                    "inlineData": {
                        "mimeType": str(item.get("mime_type", "image/png")),
                        "data": str(item["data"]),
                    }
                }
            )
        elif ptype == "image_url":
            url_obj = item.get("image_url", {})
            url = url_obj.get("url", "") if isinstance(url_obj, dict) else str(url_obj)
            parsed = parse_data_url(url)
            if parsed is not None:
                mime, data = parsed
                parts.append({"inlineData": {"mimeType": mime, "data": data}})
    return parts


def _convert_messages(
    messages: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    system_texts: list[str] = []
    contents: list[dict[str, Any]] = []

    for msg in messages:
        role = str(msg.get("role", "user")).lower()
        if role == "system":
            content = msg.get("content", "")
            if isinstance(content, str) and content:
                system_texts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        system_texts.append(str(part.get("text", "")))
            continue

        if role == "tool":
            tool_name = str(msg.get("name") or "tool")
            raw_content = msg.get("content", "")
            if isinstance(raw_content, dict):
                response_obj = raw_content
            else:
                try:
                    parsed = json.loads(str(raw_content))
                    response_obj = parsed if isinstance(parsed, dict) else {"result": parsed}
                except json.JSONDecodeError:
                    response_obj = {"result": str(raw_content)}
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": tool_name,
                                "response": response_obj,
                            }
                        }
                    ],
                }
            )
            continue

        gemini_role = "model" if role == "assistant" else "user"
        parts = _convert_content_parts(msg.get("content", ""))

        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", tc)
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            parts.append(
                {
                    "functionCall": {
                        "name": str(fn["name"]),
                        "args": args if isinstance(args, dict) else {},
                    }
                }
            )

        if parts:
            contents.append({"role": gemini_role, "parts": parts})

    system_instruction = (
        {"parts": [{"text": "\n\n".join(system_texts)}]} if system_texts else None
    )
    return system_instruction, contents


class GeminiProvider(VLMProvider):
    """Gemini REST adapter using `httpx`."""

    def __init__(
        self,
        model: str = "gemini-2.5-pro",
        api_key: str | None = None,
        base_url: str = _DEFAULT_BASE_URL,
        timeout_s: float = 120.0,
        temperature: float = 0.0,
        max_output_tokens: int = 2048,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(provider_name="gemini", model=model, is_local=False)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self._client = httpx.Client(timeout=timeout_s, transport=transport)

    def build_request_payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        system_instruction, contents = _convert_messages(messages)
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
            },
        }
        if system_instruction is not None:
            payload["systemInstruction"] = system_instruction
        if tools:
            payload["tools"] = _convert_tools(tools)
        return payload

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        image_policy: str | None = None,
    ) -> ModelResponse:
        if not self.api_key:
            raise ValueError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) for GeminiProvider")

        url = f"{self.base_url}/models/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        payload = self.build_request_payload(messages, tools=tools)

        t0 = time.perf_counter()
        resp = self._client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data: dict[str, Any] = resp.json()

        candidates = data.get("candidates") or []
        content_texts: list[str] = []
        tool_calls: list[ToolCall] = []
        raw_tool_calls: list[dict[str, Any]] = []
        finish_reason: str | None = None

        if candidates:
            cand = candidates[0]
            finish_reason = cand.get("finishReason")
            parts = (cand.get("content") or {}).get("parts") or []
            for idx, part in enumerate(parts):
                if "text" in part and part["text"] is not None:
                    content_texts.append(str(part["text"]))
                if "functionCall" in part:
                    fc = part["functionCall"]
                    args = fc.get("args")
                    raw_args = json.dumps(args, ensure_ascii=False) if args is not None else "{}"
                    parsed_args = args if isinstance(args, dict) else {}
                    tc = ToolCall(
                        id=str(fc.get("id") or f"gemini_call_{idx + 1}"),
                        name=str(fc.get("name", "")),
                        arguments=parsed_args,
                        raw_arguments=raw_args,
                    )
                    tool_calls.append(tc)
                    raw_tool_calls.append(fc)

        usage = data.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount") or 0)
        completion_tokens = int(usage.get("candidatesTokenCount") or 0)
        cached_tokens = int(usage.get("cachedContentTokenCount") or 0)

        image_tokens = 0
        for detail in usage.get("promptTokensDetails") or []:
            if isinstance(detail, dict) and str(detail.get("modality", "")).upper() == "IMAGE":
                image_tokens += int(detail.get("tokenCount") or 0)
        if image_tokens == 0:
            image_tokens = count_message_image_tokens(messages, image_policy=image_policy)

        estimated_usd = estimate_cost_usd(
            provider=self.provider_name,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        )

        return ModelResponse(
            provider=self.provider_name,
            model=self.model,
            content="\n".join(content_texts).strip(),
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            image_tokens=image_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            estimated_usd=estimated_usd,
            raw_tool_calls_json=json.dumps(raw_tool_calls, ensure_ascii=False),
            finish_reason=finish_reason,
            raw_response=data,
        )

    def close(self) -> None:
        self._client.close()
