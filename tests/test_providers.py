"""Unit tests for unified VLM providers, pricing, and .env loading."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from vision_sleuth.providers import (
    AnthropicProvider,
    GeminiProvider,
    OpenAICompatProvider,
    create_provider,
    encode_image_b64,
    estimate_cost_usd,
    load_env_file,
    lookup_price,
    make_image_message_part,
)


def test_pricing_table_and_cost_estimates() -> None:
    # Exact cloud matches
    assert estimate_cost_usd("gemini", "gemini-2.5-pro", 1_000_000, 100_000) == pytest.approx(2.25)
    assert estimate_cost_usd("openai", "gpt-4o", 1_000_000, 500_000) == pytest.approx(7.50)
    assert estimate_cost_usd(
        "anthropic",
        "claude-sonnet-4-20250514",
        1_000_000,
        100_000,
        cached_tokens=500_000,
    ) == pytest.approx(1.50 + 0.15 + 1.50)

    # Prefix match for versioned model IDs
    gemini_preview = lookup_price("gemini", "gemini-2.5-flash-preview-05-20")
    assert gemini_preview.input_per_1m == pytest.approx(0.15)
    assert gemini_preview.output_per_1m == pytest.approx(0.60)

    # Local OpenAI-compatible endpoints are always $0.0
    for prov in ("local", "ollama", "vllm", "llamacpp", "openai_compat"):
        assert estimate_cost_usd(prov, "Qwen/Qwen2.5-VL-7B-Instruct", 2_000_000, 500_000) == 0.0


def test_load_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# Comment line",
                "VS_TEST_KEY_A=alpha # inline comment",
                'export VS_TEST_KEY_B="beta value"',
                "VS_TEST_KEY_C='gamma'",
                "VS_TEST_EXISTING=from_file",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("VS_TEST_KEY_A", raising=False)
    monkeypatch.delenv("VS_TEST_KEY_B", raising=False)
    monkeypatch.delenv("VS_TEST_KEY_C", raising=False)
    monkeypatch.setenv("VS_TEST_EXISTING", "keep_me")

    loaded = load_env_file(env_file, override=False)
    assert loaded["VS_TEST_KEY_A"] == "alpha"
    assert loaded["VS_TEST_KEY_B"] == "beta value"
    assert loaded["VS_TEST_KEY_C"] == "gamma"
    assert os.environ["VS_TEST_KEY_A"] == "alpha"
    assert os.environ["VS_TEST_EXISTING"] == "keep_me"

    load_env_file(env_file, override=True)
    assert os.environ["VS_TEST_EXISTING"] == "from_file"

    assert load_env_file(tmp_path / "does_not_exist.env") == {}


def test_encode_image_helpers() -> None:
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    mime, b64 = encode_image_b64(img, fmt="png")
    assert mime == "image/png"
    assert len(b64) > 20
    part = make_image_message_part(img)
    assert part["type"] == "image_base64"
    assert part["width"] == 48
    assert part["height"] == 32


def test_gemini_provider_mock_transport() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"text": "Zooming in to read the label."},
                                {
                                    "functionCall": {
                                        "name": "crop_and_zoom",
                                        "args": {"bbox": [0.1, 0.2, 0.5, 0.6], "node_id": "root"},
                                    }
                                },
                            ]
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 1200,
                    "candidatesTokenCount": 80,
                    "cachedContentTokenCount": 200,
                    "promptTokensDetails": [{"modality": "IMAGE", "tokenCount": 516}],
                },
            },
        )

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    provider = GeminiProvider(
        model="gemini-2.5-pro",
        api_key="test-gemini-key",
        transport=httpx.MockTransport(handler),
    )
    try:
        resp = provider.generate(
            messages=[
                {"role": "system", "content": "Be exact."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What does the sign say?"},
                        make_image_message_part(img),
                    ],
                },
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "crop_and_zoom",
                        "description": "Crop ROI.",
                        "parameters": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {"bbox": {"type": "array"}},
                        },
                    },
                }
            ],
        )
    finally:
        provider.close()

    assert captured["url"].endswith("/models/gemini-2.5-pro:generateContent")
    assert captured["headers"]["x-goog-api-key"] == "test-gemini-key"
    assert captured["body"]["systemInstruction"]["parts"][0]["text"] == "Be exact."
    inline_part = captured["body"]["contents"][0]["parts"][1]["inlineData"]
    assert inline_part["mimeType"] == "image/png"
    decl_params = captured["body"]["tools"][0]["functionDeclarations"][0]["parameters"]
    assert "additionalProperties" not in decl_params

    assert resp.provider == "gemini"
    assert resp.content == "Zooming in to read the label."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "crop_and_zoom"
    assert resp.tool_calls[0].arguments["bbox"] == [0.1, 0.2, 0.5, 0.6]
    assert resp.prompt_tokens == 1200
    assert resp.image_tokens == 516
    assert resp.completion_tokens == 80
    assert resp.estimated_usd > 0.0
    assert resp.latency_ms >= 0.0


def test_openai_cloud_and_local_mock_transport() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "Checking crop.",
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {
                                        "name": "crop_and_zoom",
                                        "arguments": '{"bbox": [0.0, 0.0, 0.5, 0.5],}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 900,
                    "completion_tokens": 50,
                    "prompt_tokens_details": {"image_tokens": 255},
                },
            },
        )

    transport = httpx.MockTransport(handler)
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    messages = [
        {"role": "system", "content": "System."},
        {"role": "user", "content": [{"type": "text", "text": "Hi"}, make_image_message_part(img)]},
    ]

    cloud = OpenAICompatProvider(
        model="gpt-4o",
        provider_name="openai",
        api_key="sk-test",
        transport=transport,
    )
    try:
        cloud_resp = cloud.generate(messages, tools=[{"name": "crop_and_zoom", "parameters": {"type": "object"}}])
    finally:
        cloud.close()

    assert captured[0]["headers"]["authorization"] == "Bearer sk-test"
    assert captured[0]["body"]["messages"][1]["content"][1]["type"] == "image_url"
    assert cloud_resp.estimated_usd > 0.0
    assert cloud_resp.image_tokens == 255
    # Malformed trailing comma preserved for agent auto-repair parser
    assert cloud_resp.tool_calls[0].raw_arguments == '{"bbox": [0.0, 0.0, 0.5, 0.5],}'

    local = OpenAICompatProvider(
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        provider_name="local",
        base_url="http://127.0.0.1:8000/v1",
        transport=transport,
    )
    try:
        local_resp = local.generate(messages)
    finally:
        local.close()

    assert local.is_local is True
    assert captured[1]["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert local_resp.estimated_usd == 0.0


def test_anthropic_provider_mock_transport() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "stop_reason": "tool_use",
                "content": [
                    {"type": "text", "text": "Running OCR."},
                    {
                        "type": "tool_use",
                        "id": "toolu_123",
                        "name": "read_text",
                        "input": {"node_id": "crop_1"},
                    },
                ],
                "usage": {
                    "input_tokens": 1000,
                    "output_tokens": 60,
                    "cache_read_input_tokens": 200,
                },
            },
        )

    img = np.zeros((32, 32, 3), dtype=np.uint8)
    provider = AnthropicProvider(
        model="claude-sonnet-4-20250514",
        api_key="sk-ant-test",
        transport=httpx.MockTransport(handler),
    )
    try:
        resp = provider.generate(
            messages=[
                {"role": "system", "content": "Forensic assistant."},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Read it"}, make_image_message_part(img)],
                },
                {
                    "role": "tool",
                    "tool_call_id": "toolu_prev",
                    "name": "crop_and_zoom",
                    "content": '{"ok": true}',
                },
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "read_text",
                        "description": "OCR",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        )
    finally:
        provider.close()

    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "sk-ant-test"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert captured["body"]["system"] == "Forensic assistant."
    assert captured["body"]["messages"][0]["content"][1]["type"] == "image"
    assert captured["body"]["messages"][1]["content"][0]["type"] == "tool_result"
    assert captured["body"]["tools"][0]["input_schema"]["type"] == "object"

    assert resp.provider == "anthropic"
    assert resp.content == "Running OCR."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "toolu_123"
    assert resp.tool_calls[0].arguments == {"node_id": "crop_1"}
    assert resp.prompt_tokens == 1200
    assert resp.completion_tokens == 60
    assert resp.estimated_usd > 0.0


def test_create_provider_factory() -> None:
    g = create_provider("gemini", model="gemini-2.5-flash", api_key="k1")
    o = create_provider("openai", model="gpt-4o-mini", api_key="k2")
    a = create_provider("anthropic", model="claude-3-5-haiku-latest", api_key="k3")
    loc = create_provider("ollama", model="qwen2.5vl:7b")

    try:
        assert isinstance(g, GeminiProvider)
        assert isinstance(o, OpenAICompatProvider) and not o.is_local
        assert isinstance(a, AnthropicProvider)
        assert isinstance(loc, OpenAICompatProvider) and loc.is_local
    finally:
        g.close()
        o.close()
        a.close()
        loc.close()

    with pytest.raises(ValueError, match="Unsupported provider"):
        create_provider("unknown_vendor")


def test_local_qwen_vl_formatting_and_tool_parse() -> None:
    from vision_sleuth.providers.local_qwen_vl import (
        LocalQwenVLProvider,
        extract_local_tool_calls,
        format_qwen_messages,
    )

    tools = [
        {
            "type": "function",
            "function": {
                "name": "crop_and_zoom",
                "description": "Zoom into ROI",
                "parameters": {"type": "object", "properties": {"bbox": {"type": "array"}}},
            },
        }
    ]
    png_b64 = encode_image_b64(np.full((16, 16, 3), 255, dtype=np.uint8), fmt="png")[1]
    messages = [
        {"role": "system", "content": "You are a visual detective."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect sign."},
                {"type": "image_base64", "mime_type": "image/png", "data": png_b64},
            ],
        },
        {"role": "tool", "name": "crop_and_zoom", "content": '{"ok": true}'},
    ]
    qmsgs, pil_imgs = format_qwen_messages(messages, tools=tools)
    assert len(pil_imgs) == 1
    assert "crop_and_zoom" in qmsgs[0]["content"][0]["text"]
    assert qmsgs[-1]["role"] == "user"
    assert "[TOOL RESULT (crop_and_zoom)]" in qmsgs[-1]["content"][0]["text"]

    calls = extract_local_tool_calls(
        '```json\n{"name": "crop_and_zoom", "arguments": {"bbox": [0.1, 0.2, 0.5, 0.6]}}\n```',
        tools=tools,
    )
    assert len(calls) == 1
    assert calls[0].name == "crop_and_zoom"
    assert calls[0].arguments["bbox"] == [0.1, 0.2, 0.5, 0.6]

    prov = create_provider("local_qwen_vl")
    assert isinstance(prov, LocalQwenVLProvider)
    assert prov.is_local is True
    assert estimate_cost_usd("local", prov.model, 10000, 1000) == 0.0
