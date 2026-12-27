"""Auditable per-1M-token USD pricing table for supported VLM providers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    """USD pricing per 1M tokens."""

    input_per_1m: float
    output_per_1m: float
    cached_input_per_1m: float = 0.0
    notes: str = ""


ZERO_PRICE = ModelPrice(
    input_per_1m=0.0,
    output_per_1m=0.0,
    cached_input_per_1m=0.0,
    notes="Local OpenAI-compatible inference (no API fee)",
)

LOCAL_PROVIDERS: frozenset[str] = frozenset(
    {"local", "ollama", "vllm", "llamacpp", "openai_compat_local"}
)

# Auditable reference rates (USD per 1M tokens). Update explicitly before final benchmark runs.
PRICING_TABLE: dict[str, dict[str, ModelPrice]] = {
    "gemini": {
        "gemini-2.5-pro": ModelPrice(1.25, 10.00, 0.31, "Google Gemini 2.5 Pro (<=200k ctx)"),
        "gemini-2.5-flash": ModelPrice(0.15, 0.60, 0.0375, "Google Gemini 2.5 Flash"),
        "gemini-2.0-flash": ModelPrice(0.10, 0.40, 0.025, "Google Gemini 2.0 Flash"),
        "gemini-1.5-pro": ModelPrice(1.25, 5.00, 0.3125, "Google Gemini 1.5 Pro (<=128k ctx)"),
        "gemini-1.5-flash": ModelPrice(0.075, 0.30, 0.01875, "Google Gemini 1.5 Flash"),
        "default": ModelPrice(1.25, 10.00, 0.31, "Fallback Gemini rate"),
    },
    "openai": {
        "gpt-4.1": ModelPrice(2.00, 8.00, 0.50, "OpenAI GPT-4.1"),
        "gpt-4.1-mini": ModelPrice(0.40, 1.60, 0.10, "OpenAI GPT-4.1 mini"),
        "gpt-4.1-nano": ModelPrice(0.10, 0.40, 0.025, "OpenAI GPT-4.1 nano"),
        "gpt-4o": ModelPrice(2.50, 10.00, 1.25, "OpenAI GPT-4o"),
        "gpt-4o-mini": ModelPrice(0.15, 0.60, 0.075, "OpenAI GPT-4o mini"),
        "o4-mini": ModelPrice(1.10, 4.40, 0.275, "OpenAI o4-mini"),
        "gpt-6.3-astra": ModelPrice(2.50, 10.00, 1.25, "OpenAI-compat relay reference rate"),
        "gpt-6.2-astra": ModelPrice(2.50, 10.00, 1.25, "OpenAI-compat relay reference rate"),
        "gpt-6.2-sol": ModelPrice(2.50, 10.00, 1.25, "OpenAI-compat relay reference rate"),
        "gpt-6-astra": ModelPrice(2.50, 10.00, 1.25, "OpenAI-compat relay reference rate"),
        "default": ModelPrice(2.50, 10.00, 1.25, "Fallback OpenAI rate"),
    },
    "anthropic": {
        "claude-sonnet-4": ModelPrice(3.00, 15.00, 0.30, "Anthropic Claude Sonnet 4"),
        "claude-3-7-sonnet": ModelPrice(3.00, 15.00, 0.30, "Anthropic Claude 3.7 Sonnet"),
        "claude-3-5-sonnet": ModelPrice(3.00, 15.00, 0.30, "Anthropic Claude 3.5 Sonnet"),
        "claude-3-5-haiku": ModelPrice(0.80, 4.00, 0.08, "Anthropic Claude 3.5 Haiku"),
        "claude-3-opus": ModelPrice(15.00, 75.00, 1.50, "Anthropic Claude 3 Opus"),
        "default": ModelPrice(3.00, 15.00, 0.30, "Fallback Anthropic rate"),
    },
}


def lookup_price(provider: str, model: str) -> ModelPrice:
    """Resolve pricing for a `(provider, model)` pair.

    Local providers always resolve to `$0.0`. For versioned cloud model IDs
    (for example `gemini-2.5-pro-preview-05-06`), longest matching prefix wins.
    """
    prov = provider.strip().lower()
    mod = model.strip().lower()

    if prov in LOCAL_PROVIDERS or prov.startswith("local"):
        return ZERO_PRICE

    provider_rates = PRICING_TABLE.get(prov)
    if provider_rates is None:
        if "openai" in prov and "compat" in prov:
            return ZERO_PRICE
        return ZERO_PRICE

    if mod in provider_rates:
        return provider_rates[mod]

    best_key = ""
    for key in provider_rates:
        if key == "default":
            continue
        if mod.startswith(key) and len(key) > len(best_key):
            best_key = key
    if best_key:
        return provider_rates[best_key]

    return provider_rates["default"]


def estimate_cost_usd(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int = 0,
) -> float:
    """Estimate request cost in USD from token counts and `PRICING_TABLE`."""
    price = lookup_price(provider, model)
    p_tok = max(0, int(prompt_tokens))
    c_tok = max(0, int(completion_tokens))
    cached_tok = max(0, min(p_tok, int(cached_tokens)))
    billable_prompt = p_tok - cached_tok

    usd = (
        (billable_prompt / 1_000_000.0) * price.input_per_1m
        + (cached_tok / 1_000_000.0) * price.cached_input_per_1m
        + (c_tok / 1_000_000.0) * price.output_per_1m
    )
    return round(usd, 8)
