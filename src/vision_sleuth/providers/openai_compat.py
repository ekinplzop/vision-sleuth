"""Pure httpx REST adapter for OpenAI and OpenAI-compatible local servers."""

from __future__ import annotations

import json
import os
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from vision_sleuth.providers.base import (
    ModelResponse,
    ToolCall,
    VLMProvider,
    count_message_image_tokens,
)
from vision_sleuth.providers.pricing import LOCAL_PROVIDERS, estimate_cost_usd

_DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


def _is_local_url(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith(".local")


def _convert_content(content: Any) -> Any:
    if isinstance(content, str) or content is None:
        return content or ""
    if not isinstance(content, list):
        return str(content)
    out: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            out.append({"type": "text", "text": str(part)})
            continue
        ptype = part.get("type")
        if ptype == "image_base64":
            mime = str(part.get("mime_type", "image/png"))
            data = str(part["data"])
            out.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{data}"},
                }
            )
        elif ptype == "image_url":
            url_val = part.get("image_url")
            if isinstance(url_val, str):
                out.append({"type": "image_url", "image_url": {"url": url_val}})
            else:
                out.append({"type": "image_url", "image_url": dict(url_val or {})})
        else:
            out.append(dict(part))
    return out


def _convert_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role", "user")).lower()
        entry: dict[str, Any] = {"role": role, "content": _convert_content(msg.get("content", ""))}
        if role == "assistant" and msg.get("tool_calls"):
            entry["tool_calls"] = msg["tool_calls"]
        if role == "tool":
            if msg.get("tool_call_id"):
                entry["tool_call_id"] = str(msg["tool_call_id"])
            if msg.get("name"):
                entry["name"] = str(msg["name"])
            if not isinstance(entry["content"], str):
                entry["content"] = json.dumps(entry["content"], ensure_ascii=False)
        converted.append(entry)
    return converted


class OpenAICompatProvider(VLMProvider):
    """Adapter for OpenAI Chat Completions and local OpenAI-compatible endpoints."""

    def __init__(
        self,
        model: str = "gpt-4o",
        provider_name: str = "openai",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 120.0,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_base = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or _DEFAULT_OPENAI_BASE_URL
        ).rstrip("/")
        prov_norm = provider_name.strip().lower()
        local_mode = prov_norm in LOCAL_PROVIDERS or _is_local_url(resolved_base)
        effective_provider = "local" if (local_mode and prov_norm == "openai") else prov_norm
        super().__init__(provider_name=effective_provider, model=model, is_local=local_mode)
        self.base_url = resolved_base
        self.api_key = (
            api_key
            or os.environ.get("OPENAI_API_KEY")
            or ("local-no-key" if local_mode else "")
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = httpx.Client(timeout=timeout_s, transport=transport)

    def build_request_payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _convert_messages(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            normalized_tools: list[dict[str, Any]] = []
            for tool in tools:
                if tool.get("type") == "function" and "function" in tool:
                    normalized_tools.append(tool)
                else:
                    normalized_tools.append({"type": "function", "function": tool})
            payload["tools"] = normalized_tools
            payload["tool_choice"] = "auto"
        return payload

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        image_policy: str | None = None,
    ) -> ModelResponse:
        if not self.is_local and not self.api_key:
            raise ValueError("Missing OPENAI_API_KEY for OpenAI cloud provider")

        url = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = self.build_request_payload(messages, tools=tools)

        retry_statuses = {429, 500, 502, 503, 504}
        t0 = time.perf_counter()
        resp: httpx.Response | None = None
        last_exc: Exception | None = None
        max_attempts = 4
        for attempt in range(max_attempts):
            try:
                resp = self._client.post(url, headers=headers, json=payload)
                if resp.status_code in retry_statuses and attempt < max_attempts - 1:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                break
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < max_attempts - 1:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise
        if resp is None:
            raise last_exc or RuntimeError("OpenAI-compatible request failed without response")
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data: dict[str, Any] = resp.json()

        choices = data.get("choices") or []
        content = ""
        tool_calls: list[ToolCall] = []
        raw_tool_calls: list[dict[str, Any]] = []
        finish_reason: str | None = None

        if choices:
            choice = choices[0]
            finish_reason = choice.get("finish_reason")
            message = choice.get("message") or {}
            msg_content = message.get("content")
            if isinstance(msg_content, str):
                content = msg_content.strip()
            elif isinstance(msg_content, list):
                content = "\n".join(
                    str(p.get("text", "")) for p in msg_content if isinstance(p, dict)
                ).strip()

            for idx, tc_raw in enumerate(message.get("tool_calls") or []):
                fn = tc_raw.get("function") or {}
                raw_args = fn.get("arguments")
                raw_args_str = (
                    raw_args
                    if isinstance(raw_args, str)
                    else json.dumps(raw_args or {}, ensure_ascii=False)
                )
                parsed_args: dict[str, Any] = {}
                if isinstance(raw_args, dict):
                    parsed_args = raw_args
                elif isinstance(raw_args, str) and raw_args.strip():
                    try:
                        decoded = json.loads(raw_args)
                        if isinstance(decoded, dict):
                            parsed_args = decoded
                    except json.JSONDecodeError:
                        parsed_args = {}
                tool_calls.append(
                    ToolCall(
                        id=str(tc_raw.get("id") or f"openai_call_{idx + 1}"),
                        name=str(fn.get("name", "")),
                        arguments=parsed_args,
                        raw_arguments=raw_args_str,
                    )
                )
                raw_tool_calls.append(tc_raw)

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(details.get("cached_tokens") or 0)
        image_tokens = int(details.get("image_tokens") or 0)
        if image_tokens == 0:
            image_tokens = count_message_image_tokens(messages, image_policy=image_policy)

        estimated_usd = (
            0.0
            if self.is_local
            else estimate_cost_usd(
                provider=self.provider_name,
                model=self.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
            )
        )

        return ModelResponse(
            provider=self.provider_name,
            model=self.model,
            content=content,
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
