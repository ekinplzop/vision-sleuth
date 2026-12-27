"""Local pure-PyTorch Qwen2.5-VL provider (RTX 5070 Ti offline Tier 4, $0.0 API cost)."""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image

from vision_sleuth.core.vram_monitor import clear_cuda_cache
from vision_sleuth.providers.base import ModelResponse, ToolCall, VLMProvider

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_LOCAL_DIR = REPO_ROOT / "models" / "qwen2.5-vl-3b-instruct"


def _resolve_model_source(model_id: str | Path | None) -> tuple[str, str]:
    if model_id is None:
        if (DEFAULT_LOCAL_DIR / "config.json").is_file():
            return str(DEFAULT_LOCAL_DIR), DEFAULT_MODEL_ID
        return DEFAULT_MODEL_ID, DEFAULT_MODEL_ID
    src = str(model_id)
    if Path(src).is_dir():
        return src, Path(src).name
    local_guess = REPO_ROOT / "models" / src.split("/")[-1].lower()
    if (local_guess / "config.json").is_file():
        return str(local_guess), src
    return src, src


def _tool_protocol_prompt(tools: list[dict[str, Any]] | None) -> str:
    if not tools:
        return ""
    compact = []
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        compact.append(
            {
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {}),
            }
        )
    return (
        "\n\nTo call a tool, respond ONLY with a JSON object in a ```json block:\n"
        '{"name": "<tool_name>", "arguments": { ... }}\n'
        "When ready to answer, call submit_answer with {\"answer\": \"...\"}.\n"
        f"Available tools: {json.dumps(compact, ensure_ascii=False)}"
    )


def format_qwen_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    """Convert VisionSleuth unified messages into Qwen2.5-VL chat template format."""
    qwen_msgs: list[dict[str, Any]] = []
    pil_images: list[Image.Image] = []
    tool_suffix = _tool_protocol_prompt(tools)
    system_appended = False

    for msg in messages:
        role = str(msg.get("role", "user")).lower()
        if role == "tool":
            role = "user"
            raw_content = f"[TOOL RESULT ({msg.get('name', 'tool')})]: {msg.get('content', '')}"
            qwen_msgs.append({"role": role, "content": [{"type": "text", "text": raw_content}]})
            continue

        content = msg.get("content", "")
        parts: list[dict[str, Any]] = []
        if isinstance(content, str):
            text = content
            if role == "system" and tool_suffix and not system_appended:
                text = text + tool_suffix
                system_appended = True
            parts.append({"type": "text", "text": text})
        elif isinstance(content, list):
            for p in content:
                if not isinstance(p, dict):
                    parts.append({"type": "text", "text": str(p)})
                    continue
                ptype = p.get("type")
                if ptype == "text":
                    parts.append({"type": "text", "text": str(p.get("text", ""))})
                elif ptype == "image_base64":
                    raw = base64.b64decode(str(p["data"]))
                    img = Image.open(io.BytesIO(raw)).convert("RGB")
                    pil_images.append(img)
                    parts.append({"type": "image", "image": img})
            if role == "system" and tool_suffix and not system_appended:
                parts.append({"type": "text", "text": tool_suffix})
                system_appended = True
        qwen_msgs.append({"role": role, "content": parts})

    if tool_suffix and not system_appended:
        qwen_msgs.insert(0, {"role": "system", "content": [{"type": "text", "text": tool_suffix.strip()}]})

    return qwen_msgs, pil_images


def extract_local_tool_calls(text: str, tools: list[dict[str, Any]] | None = None) -> list[ToolCall]:
    """Parse JSON tool calls from Qwen2.5-VL text output using VisionSleuth's parser."""
    from vision_sleuth.agent.parser import parse_tool_calls_from_response

    allowed = {
        str((t.get("function", t) if isinstance(t, dict) else {}).get("name", ""))
        for t in (tools or [])
    }
    resp = ModelResponse(provider="local", model="local-qwen-vl", content=text)
    calls, _errors, _repaired = parse_tool_calls_from_response(resp)
    if allowed:
        calls = [c for c in calls if c.name in allowed]
    return calls


class LocalQwenVLProvider(VLMProvider):
    """Offline local Qwen2.5-VL-3B/7B provider executing directly on CUDA in bf16 ($0.0 cost)."""

    def __init__(
        self,
        model: str | Path | None = None,
        device: str | None = None,
        dtype: str = "bfloat16",
        max_new_tokens: int = 256,
        **_: Any,
    ) -> None:
        source, version = _resolve_model_source(model)
        super().__init__(provider_name="local", model=version, is_local=True)
        self.model_source = source
        self._requested_device = device
        self._requested_dtype = dtype
        self.max_new_tokens = int(max_new_tokens)
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "cpu"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        dev = (
            self._requested_device
            if self._requested_device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._device = dev
        torch_dtype = torch.bfloat16 if (dev.startswith("cuda") and self._requested_dtype != "float32") else torch.float32
        self._processor = AutoProcessor.from_pretrained(self.model_source)
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_source,
            dtype=torch_dtype,
        ).to(dev)
        self._model.eval()

    def unload(self) -> None:
        self._model = None
        self._processor = None
        clear_cuda_cache()

    def close(self) -> None:
        self.unload()

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        image_policy: str | None = None,
    ) -> ModelResponse:
        self.load()
        import torch

        t0 = time.perf_counter()
        qwen_msgs, pil_images = format_qwen_messages(messages, tools=tools)
        prompt_text = self._processor.apply_chat_template(
            qwen_msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._processor(
            text=[prompt_text],
            images=pil_images if pil_images else None,
            padding=True,
            return_tensors="pt",
        ).to(self._device)

        prompt_tokens = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        new_tokens = generated[0, prompt_tokens:]
        completion_tokens = int(new_tokens.shape[0])
        text = self._processor.decode(new_tokens, skip_special_tokens=True).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        tool_calls = extract_local_tool_calls(text, tools=tools) if tools else []
        raw_tc = json.dumps(
            [{"id": tc.id, "name": tc.name, "arguments": tc.arguments} for tc in tool_calls],
            ensure_ascii=False,
        )
        return ModelResponse(
            provider=self.provider_name,
            model=self.model,
            content=text,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            image_tokens=0,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            estimated_usd=0.0,
            raw_tool_calls_json=raw_tc,
            finish_reason="stop",
        )
