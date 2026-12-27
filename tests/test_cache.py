"""Unit tests for the deterministic two-tier SHA256 ToolCache."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vision_sleuth.tools.cache import (
    ToolCache,
    canonical_digest,
    decode_mask,
    encode_mask,
    hash_image,
    make_cache_key,
)


def test_hash_image_and_cache_key_determinism() -> None:
    img_a = np.arange(64 * 48 * 3, dtype=np.uint8).reshape(48, 64, 3)
    img_b = img_a.copy()
    assert hash_image(img_a) == hash_image(img_b)

    img_c = img_a.copy()
    img_c[0, 0, 0] ^= 1
    assert hash_image(img_a) != hash_image(img_c)

    k1 = make_cache_key("grounding_dino", "v1", hash_image(img_a), {"a": 1, "b": 2})
    k2 = make_cache_key("grounding_dino", "v1", hash_image(img_b), {"b": 2, "a": 1})
    k3 = make_cache_key("grounding_dino", "v2", hash_image(img_a), {"a": 1, "b": 2})
    assert k1 == k2
    assert k1 != k3


def test_mask_encode_decode_lossless() -> None:
    rng = np.random.default_rng(42)
    mask = (rng.random((120, 160)) > 0.65).astype(np.uint8)
    enc = encode_mask(mask)
    assert enc["encoding"] == "zlib_b64_u8"
    assert enc["shape"] == [120, 160]
    dec = decode_mask(enc)
    assert dec.dtype == np.uint8
    assert np.array_equal(mask, dec)


def test_l1_l2_persistence_and_byte_equality(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache = ToolCache(cache_dir=cache_dir, max_memory_items=4)
    key = make_cache_key("rapid_ocr", "v1", "abc", {"min_score": 0.3})
    payload = {"items": [{"text": "STOP", "score": 0.99, "bbox_xyxy": [1, 2, 30, 20]}]}

    val, tier = cache.get(key, tool_name="rapid_ocr")
    assert val is None and tier is None
    assert cache.misses == 1

    cache.put(key, "rapid_ocr", payload)

    # L1 hit + mutation isolation check
    val_l1, tier_l1 = cache.get(key, tool_name="rapid_ocr")
    assert tier_l1 == "l1"
    assert canonical_digest(val_l1) == canonical_digest(payload)
    assert val_l1 is not None
    val_l1["items"].clear()

    # Fresh cache instance -> L2 disk hit, still byte-identical to original
    cache_fresh = ToolCache(cache_dir=cache_dir, max_memory_items=4)
    val_l2, tier_l2 = cache_fresh.get(key, tool_name="rapid_ocr")
    assert tier_l2 == "l2"
    assert canonical_digest(val_l2) == canonical_digest(payload)

    # Subsequent call on fresh instance hits L1
    val_l1_again, tier_l1_again = cache_fresh.get(key, tool_name="rapid_ocr")
    assert tier_l1_again == "l1"
    assert canonical_digest(val_l1_again) == canonical_digest(payload)
    assert cache_fresh.hit_rate == 1.0
