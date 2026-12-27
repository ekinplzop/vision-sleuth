"""Unified VLM provider factory and exports."""

from __future__ import annotations

from typing import Any

from vision_sleuth.providers.anthropic import AnthropicProvider
from vision_sleuth.providers.base import (
    ModelResponse,
    ToolCall,
    VLMProvider,
    encode_image_b64,
    estimate_image_tokens,
    load_env_file,
    make_image_message_part,
)
from vision_sleuth.providers.gemini import GeminiProvider
from vision_sleuth.providers.local_qwen_vl import LocalQwenVLProvider
from vision_sleuth.providers.openai_compat import OpenAICompatProvider
from vision_sleuth.providers.pricing import (
    LOCAL_PROVIDERS,
    PRICING_TABLE,
    ModelPrice,
    estimate_cost_usd,
    lookup_price,
)


def create_provider(
    provider: str,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    **kwargs: Any,
) -> VLMProvider:
    """Instantiate a VLM adapter by provider name."""
    prov = provider.strip().lower()
    if prov == "gemini":
        return GeminiProvider(
            model=model or "gemini-2.5-pro",
            api_key=api_key,
            base_url=base_url or "https://generativelanguage.googleapis.com/v1beta",
            **kwargs,
        )
    if prov == "anthropic":
        return AnthropicProvider(
            model=model or "claude-sonnet-4-20250514",
            api_key=api_key,
            base_url=base_url or "https://api.anthropic.com/v1",
            **kwargs,
        )
    if prov == "openai":
        return OpenAICompatProvider(
            model=model or "gpt-4o",
            provider_name="openai",
            api_key=api_key,
            base_url=base_url,
            **kwargs,
        )
    if prov in {"local_qwen_vl", "qwen_local"}:
        return LocalQwenVLProvider(model=model, **kwargs)
    if prov in LOCAL_PROVIDERS or prov in {"openai_compat", "openai-compatible"}:
        return OpenAICompatProvider(
            model=model or "Qwen/Qwen2.5-VL-7B-Instruct",
            provider_name="local" if prov in LOCAL_PROVIDERS else prov,
            api_key=api_key,
            base_url=base_url or "http://127.0.0.1:8000/v1",
            **kwargs,
        )
    raise ValueError(
        f"Unsupported provider '{provider}'. "
        "Choose from: gemini, openai, anthropic, openai_compat, local, ollama, vllm, llamacpp."
    )


__all__ = [
    "LOCAL_PROVIDERS",
    "PRICING_TABLE",
    "AnthropicProvider",
    "GeminiProvider",
    "LocalQwenVLProvider",
    "ModelPrice",
    "ModelResponse",
    "OpenAICompatProvider",
    "ToolCall",
    "VLMProvider",
    "create_provider",
    "encode_image_b64",
    "estimate_cost_usd",
    "estimate_image_tokens",
    "load_env_file",
    "lookup_price",
    "make_image_message_part",
]
