"""Deterministic two-tier (L1 memory + L2 disk) SHA256 tool result cache."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np


def hash_image(image: np.ndarray) -> str:
    """Compute a deterministic SHA256 digest over image shape, dtype, and pixels."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray image, got {type(image).__name__}")
    contiguous = np.ascontiguousarray(image)
    h = hashlib.sha256()
    h.update(f"{contiguous.shape}|{contiguous.dtype}|".encode("ascii"))
    h.update(contiguous.tobytes())
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    """Serialize a JSON-compatible payload into canonical deterministic text."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_digest(obj: Any) -> str:
    """SHA256 digest of the canonical JSON representation of `obj`."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def make_cache_key(
    tool_name: str,
    model_version: str,
    image_sha256: str,
    params: dict[str, Any],
) -> str:
    """Build deterministic SHA256 cache key for a visual tool invocation."""
    payload = {
        "tool_name": str(tool_name),
        "model_version": str(model_version),
        "image_sha256": str(image_sha256),
        "params": params,
    }
    return canonical_digest(payload)


def encode_mask(mask: np.ndarray) -> dict[str, Any]:
    """Encode a 2D binary mask compactly and losslessly as zlib+base64 JSON."""
    arr = (np.asarray(mask) > 0).astype(np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {arr.shape}")
    compressed = zlib.compress(np.ascontiguousarray(arr).tobytes(), level=6)
    return {
        "encoding": "zlib_b64_u8",
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "data": base64.b64encode(compressed).decode("ascii"),
    }


def decode_mask(encoded: dict[str, Any]) -> np.ndarray:
    """Decode a mask produced by `encode_mask` back into a 2D uint8 array (0/1)."""
    if encoded.get("encoding") != "zlib_b64_u8":
        raise ValueError(f"Unsupported mask encoding: {encoded.get('encoding')}")
    h, w = int(encoded["shape"][0]), int(encoded["shape"][1])
    raw = zlib.decompress(base64.b64decode(encoded["data"].encode("ascii")))
    arr = np.frombuffer(raw, dtype=np.uint8)
    if arr.size != h * w:
        raise ValueError(f"Decoded mask byte count {arr.size} != {h}x{w}")
    return arr.reshape((h, w)).copy()


class ToolCache:
    """Two-tier deterministic cache storing canonical JSON strings.

    L1 holds an in-memory LRU `OrderedDict[key, canonical_json_str]`.
    L2 persists `<cache_dir>/<tool_name>/<key>.json` atomically on disk.
    """

    def __init__(
        self,
        cache_dir: str | Path = ".cache/tool_cache",
        max_memory_items: int = 256,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_memory_items = max(1, int(max_memory_items))
        self._l1: OrderedDict[str, str] = OrderedDict()
        self._key_index: dict[str, Path] = {}
        self.hits_l1 = 0
        self.hits_l2 = 0
        self.misses = 0

    @property
    def total_hits(self) -> int:
        return self.hits_l1 + self.hits_l2

    @property
    def total_requests(self) -> int:
        return self.total_hits + self.misses

    @property
    def hit_rate(self) -> float:
        total = self.total_requests
        return float(self.total_hits) / float(total) if total > 0 else 0.0

    def reset_stats(self) -> None:
        self.hits_l1 = 0
        self.hits_l2 = 0
        self.misses = 0

    def _disk_path(self, tool_name: str, key: str) -> Path:
        safe_tool = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in tool_name)
        return self.cache_dir / safe_tool / f"{key}.json"

    def _remember_l1(self, key: str, raw_json: str) -> None:
        if key in self._l1:
            self._l1.move_to_end(key)
        self._l1[key] = raw_json
        while len(self._l1) > self.max_memory_items:
            self._l1.popitem(last=False)

    def get(self, key: str, tool_name: str | None = None) -> tuple[Any | None, str | None]:
        """Retrieve `(deserialized_value, tier)` where tier is `'l1'`, `'l2'`, or `None`."""
        if key in self._l1:
            self._l1.move_to_end(key)
            self.hits_l1 += 1
            return json.loads(self._l1[key]), "l1"

        disk_path = self._key_index.get(key)
        if disk_path is None and tool_name is not None:
            candidate = self._disk_path(tool_name, key)
            if candidate.is_file():
                disk_path = candidate
        if disk_path is None and self.cache_dir.is_dir():
            for match in self.cache_dir.glob(f"*/{key}.json"):
                if match.is_file():
                    disk_path = match
                    break

        if disk_path is not None and disk_path.is_file():
            raw = disk_path.read_text(encoding="utf-8")
            self._key_index[key] = disk_path
            self._remember_l1(key, raw)
            self.hits_l2 += 1
            return json.loads(raw), "l2"

        self.misses += 1
        return None, None

    def put(self, key: str, tool_name: str, value: Any) -> Path:
        """Persist `value` atomically to L1 and L2 cache."""
        raw = canonical_json(value)
        self._remember_l1(key, raw)
        disk_path = self._disk_path(tool_name, key)
        disk_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = disk_path.with_suffix(f".{os.getpid()}.tmp")
        tmp_path.write_text(raw, encoding="utf-8")
        os.replace(tmp_path, disk_path)
        self._key_index[key] = disk_path
        return disk_path

    def clear_memory(self) -> None:
        self._l1.clear()

    def clear(self) -> None:
        self._l1.clear()
        self._key_index.clear()
        if self.cache_dir.is_dir():
            for f in self.cache_dir.rglob("*.json"):
                f.unlink(missing_ok=True)
        self.reset_stats()

    def stats(self) -> dict[str, Any]:
        return {
            "hits_l1": self.hits_l1,
            "hits_l2": self.hits_l2,
            "misses": self.misses,
            "total_hits": self.total_hits,
            "total_requests": self.total_requests,
            "hit_rate": round(self.hit_rate, 6),
            "l1_items": len(self._l1),
        }
