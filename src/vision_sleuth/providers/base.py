"""Unified VLM provider interface, response models, and `.env` loader."""

from __future__ import annotations

import base64
import math
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    """Normalized tool invocation emitted by a VLM provider."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None


class ModelResponse(BaseModel):
    """Normalized response and accounting record from a single VLM call."""

    provider: str
    model: str
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    prompt_tokens: int = 0
    image_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_usd: float = 0.0
    raw_tool_calls_json: str = "[]"
    finish_reason: str | None = None
    raw_response: dict[str, Any] | None = None


def load_env_file(path: str | Path = ".env", override: bool = False) -> dict[str, str]:
    """Load simple `KEY=VALUE` pairs from a `.env` file without extra dependencies."""
    env_path = Path(path)
    if not env_path.is_file():
        return {}

    loaded: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()

        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded


def encode_image_b64(
    image: np.ndarray | bytes | str | Path,
    fmt: str = "png",
) -> tuple[str, str]:
    """Encode a BGR numpy array, raw bytes, or file path into `(mime_type, base64_str)`."""
    ext = fmt.strip().lower().lstrip(".")
    if ext == "jpg":
        ext = "jpeg"
    mime_type = f"image/{ext}"

    if isinstance(image, (str, Path)):
        path = Path(image)
        suffix = path.suffix.lower().lstrip(".")
        if suffix in {"jpg", "jpeg", "png", "webp"}:
            mime_type = f"image/{'jpeg' if suffix == 'jpg' else suffix}"
        return mime_type, base64.b64encode(path.read_bytes()).decode("ascii")

    if isinstance(image, bytes):
        return mime_type, base64.b64encode(image).decode("ascii")

    encode_ext = ".jpg" if ext == "jpeg" else f".{ext}"
    ok, buf = cv2.imencode(encode_ext, image)
    if not ok:
        raise ValueError(f"Failed to encode image as {encode_ext}")
    return mime_type, base64.b64encode(buf.tobytes()).decode("ascii")


def estimate_image_tokens(width: int, height: int, policy: str = "foveated") -> int:
    """Estimate vision tokens using a 512px tile approximation when API omits breakdown."""
    w = max(1, int(width))
    h = max(1, int(height))
    if policy == "low":
        return 85
    tiles_x = math.ceil(w / 512.0)
    tiles_y = math.ceil(h / 512.0)
    return 85 + 170 * tiles_x * tiles_y


def parse_data_url(url: str) -> tuple[str, str] | None:
    """Parse a `data:<mime>;base64,<payload>` URL into `(mime_type, base64_data)`."""
    if not url.startswith("data:") or ";base64," not in url:
        return None
    header, payload = url.split(";base64,", 1)
    mime_type = header[5:] or "image/png"
    return mime_type, payload


def make_image_message_part(
    image: np.ndarray,
    fmt: str = "png",
) -> dict[str, Any]:
    """Create a unified multimodal image content part from a BGR image array."""
    h, w = image.shape[:2]
    mime_type, b64 = encode_image_b64(image, fmt=fmt)
    return {
        "type": "image_base64",
        "mime_type": mime_type,
        "data": b64,
        "width": int(w),
        "height": int(h),
    }


def count_message_image_tokens(
    messages: list[dict[str, Any]],
    image_policy: str | None = None,
) -> int:
    """Sum estimated image tokens across all image parts in `messages`."""
    policy = image_policy or "foveated"
    total = 0
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype in {"image_base64", "image_url"}:
                total += estimate_image_tokens(
                    int(part.get("width", 512)),
                    int(part.get("height", 512)),
                    policy=policy,
                )
    return total


class VLMProvider(ABC):
    """Abstract base class for unified VLM adapters."""

    provider_name: str
    model: str
    is_local: bool = False

    def __init__(self, provider_name: str, model: str, is_local: bool = False) -> None:
        self.provider_name = provider_name
        self.model = model
        self.is_local = is_local

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        image_policy: str | None = None,
    ) -> ModelResponse:
        """Send chat/vision messages and optional tool schemas, returning `ModelResponse`."""

    def close(self) -> None:  # noqa: B027
        """Release underlying HTTP resources if any."""

    def __enter__(self) -> VLMProvider:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
