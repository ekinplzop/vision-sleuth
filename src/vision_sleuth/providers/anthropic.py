"""Pure httpx REST adapter for Anthropic Messages API."""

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

_DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
_ANTHROPIC_VERSION = "2023-06-01"


def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function", tool)
        schema = fn.get("parameters") or {"type": "object", "properties": {}}
        converted.append(
            {
                "name": str(fn["name"]),
                "description": str(fn.get("description", "")),
                "input_schema": schema,
            }
        )
    return converted


def _convert_content_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, list):
        return []
    blocks: list[dict[str, Any]] = []
    for item in content:
        if not isinstance(item, dict):
            blocks.append({"type": "text", "text": str(item)})
            continue
        ptype = item.get("type")
        if ptype == "text":
            text = str(item.get("text", ""))
            if text:
                blocks.append({"type": "text", "text": text})
        elif ptype == "image_base64":
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": str(item.get("mime_type", "image/png")),
                        "data": str(item["data"]),
                    },
                }
            )
        elif ptype == "image_url":
            url_obj = item.get("image_url", {})
            url = url_obj.get("url", "") if isinstance(url_obj, dict) else str(url_obj)
            parsed = parse_data_url(url)
            if parsed is not None:
                mime, data = parsed
                blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": mime,
                            "data": data,
                        },
                    }
                )
    return blocks


def _convert_messages(
    messages: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    system_texts: list[str] = []
    converted: list[dict[str, Any]] = []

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
            tool_content = msg.get("content", "")
            if not isinstance(tool_content, str):
                tool_content = json.dumps(tool_content, ensure_ascii=False)
            converted.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": str(msg.get("tool_call_id") or "tool_call"),
                            "content": tool_content,
                        }
                    ],
                }
            )
            continue

        anth_role = "assistant" if role == "assistant" else "user"
        blocks = _convert_content_blocks(msg.get("content", ""))
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", tc)
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": str(tc.get("id") or f"tool_use_{idx + 1}"),
                    "name": str(fn["name"]),
                    "input": args if isinstance(args, dict) else {},
                }
            )

        if blocks:
            converted.append({"role": anth_role, "content": blocks})

    system_prompt = "\n\n".join(system_texts) if system_texts else None
    return system_prompt, converted


class AnthropicProvider(VLMProvider):
    """Anthropic Messages API adapter using `httpx`."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: str | None = None,
        base_url: str = _DEFAULT_BASE_URL,
        timeout_s: float = 120.0,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(provider_name="anthropic", model=model, is_local=False)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or ""
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = httpx.Client(timeout=timeout_s, transport=transport)

    def build_request_payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        system_prompt, anth_messages = _convert_messages(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": anth_messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if system_prompt:
            payload["system"] = system_prompt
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
            raise ValueError("Missing ANTHROPIC_API_KEY for AnthropicProvider")

        url = f"{self.base_url}/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": _ANTHROPIC_VERSION,
        }
        payload = self.build_request_payload(messages, tools=tools)

        t0 = time.perf_counter()
        resp = self._client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data: dict[str, Any] = resp.json()

        content_texts: list[str] = []
        tool_calls: list[ToolCall] = []
        raw_tool_calls: list[dict[str, Any]] = []

        for idx, block in enumerate(data.get("content") or []):
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                content_texts.append(str(block.get("text", "")))
            elif btype == "tool_use":
                inp = block.get("input")
                parsed_args = inp if isinstance(inp, dict) else {}
                tool_calls.append(
                    ToolCall(
                        id=str(block.get("id") or f"anth_call_{idx + 1}"),
                        name=str(block.get("name", "")),
                        arguments=parsed_args,
                        raw_arguments=json.dumps(inp if inp is not None else {}, ensure_ascii=False),
                    )
                )
                raw_tool_calls.append(block)

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        cached_tokens = int(usage.get("cache_read_input_tokens") or 0)
        image_tokens = count_message_image_tokens(messages, image_policy=image_policy)

        estimated_usd = estimate_cost_usd(
            provider=self.provider_name,
            model=self.model,
            prompt_tokens=prompt_tokens + cached_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        )

        return ModelResponse(
            provider=self.provider_name,
            model=self.model,
            content="\n".join(content_texts).strip(),
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens + cached_tokens,
            image_tokens=image_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            estimated_usd=estimated_usd,
            raw_tool_calls_json=json.dumps(raw_tool_calls, ensure_ascii=False),
            finish_reason=data.get("stop_reason"),
            raw_response=data,
        )

    def close(self) -> None:
        self._client.close()
