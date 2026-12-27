"""Download and verify Phase 2 local visual expert model weights (ModelScope-first, Xet-free)."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
CHUNK_SIZE = 16 * 1024 * 1024
MAX_WORKERS = 8
SOCKET_TIMEOUT = 45
MAX_RETRIES = 6

MODEL_SPECS: tuple[dict[str, object], ...] = (
    {
        "repo_id": "IDEA-Research/grounding-dino-base",
        "local_name": "grounding-dino-base",
        "files": (
            "config.json",
            "preprocessor_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
            "model.safetensors",
        ),
    },
    {
        "repo_id": "facebook/sam2.1-hiera-small",
        "local_name": "sam2.1-hiera-small",
        "files": (
            "config.json",
            "preprocessor_config.json",
            "processor_config.json",
            "model.safetensors",
        ),
    },
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _candidate_urls(repo_id: str, filename: str, primary: str) -> list[str]:
    urls: list[str] = []
    if primary == "modelscope":
        urls.append(f"https://www.modelscope.cn/models/{repo_id}/resolve/master/{filename}")
        urls.append(f"https://hf-mirror.com/{repo_id}/resolve/main/{filename}")
        urls.append(f"https://huggingface.co/{repo_id}/resolve/main/{filename}")
    else:
        base = primary.rstrip("/")
        urls.append(f"{base}/{repo_id}/resolve/main/{filename}")
        urls.append(f"https://www.modelscope.cn/models/{repo_id}/resolve/master/{filename}")
        urls.append(f"https://huggingface.co/{repo_id}/resolve/main/{filename}")
    return list(dict.fromkeys(urls))


def _probe_file(urls: list[str]) -> tuple[str, int, bool]:
    """Return `(resolved_url, total_size, supports_range)`."""
    last_exc: Exception | None = None
    for url in urls:
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=SOCKET_TIMEOUT) as resp:
                cr = resp.headers.get("Content-Range", "")
                if resp.status == 206 and "/" in cr:
                    return resp.geturl(), int(cr.rsplit("/", 1)[1]), True
                cl = resp.headers.get("Content-Length")
                if cl:
                    return resp.geturl(), int(cl), False
                return resp.geturl(), 0, False
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    raise RuntimeError(f"Failed to probe {urls}: {last_exc}")


def _download_small_or_stream(urls: list[str], dest: Path, expected_size: int = 0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES):
        url = urls[attempt % len(urls)]
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            t0 = time.monotonic()
            last_log = t0
            written = 0
            with urllib.request.urlopen(req, timeout=SOCKET_TIMEOUT) as resp, tmp.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or expected_size or 0)
                while True:
                    buf = resp.read(512 * 1024)
                    if not buf:
                        break
                    out.write(buf)
                    written += len(buf)
                    now = time.monotonic()
                    if total > 5_000_000 and now - last_log >= 5.0:
                        spd = written / max(0.001, now - t0) / (1024**2)
                        pct = 100.0 * written / total
                        print(
                            f"  {dest.name}: {written / 1024**2:.1f}/{total / 1024**2:.1f} MB "
                            f"({pct:.1f}%) @ {spd:.2f} MB/s",
                            flush=True,
                        )
                        last_log = now
            if total > 0 and written != total:
                raise RuntimeError(f"Short read {written} != {total}")
            os.replace(tmp, dest)
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            tmp.unlink(missing_ok=True)
            time.sleep(min(4.0, 0.8 * (attempt + 1)))
    raise RuntimeError(f"Failed downloading {dest.name}: {last_exc}")


def _download_chunk(
    idx: int,
    start: int,
    end: int,
    part_path: Path,
    url: str,
    progress_cb,
) -> int:
    expected = end - start + 1
    if part_path.is_file() and part_path.stat().st_size == expected:
        progress_cb(expected)
        return expected

    tmp_path = part_path.with_suffix(".tmp")
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=SOCKET_TIMEOUT) as resp:
                if resp.status != 206:
                    raise RuntimeError(f"Expected 206, got {resp.status}")
                written = 0
                with tmp_path.open("wb") as out:
                    while True:
                        buf = resp.read(256 * 1024)
                        if not buf:
                            break
                        out.write(buf)
                        written += len(buf)
                        progress_cb(len(buf))
                if written != expected:
                    progress_cb(-written)
                    raise RuntimeError(f"Chunk {idx} short read {written} != {expected}")
            os.replace(tmp_path, part_path)
            return expected
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if tmp_path.exists():
                with contextlib.suppress(OSError):
                    progress_cb(-tmp_path.stat().st_size)
                tmp_path.unlink(missing_ok=True)
            time.sleep(min(4.0, 0.8 * (attempt + 1)))
    raise RuntimeError(f"Chunk {idx} failed: {last_exc}")


def _download_large(repo_id: str, filename: str, dest: Path, urls: list[str]) -> None:
    resolved_url, total_size, supports_range = _probe_file(urls)
    if not supports_range or total_size < CHUNK_SIZE * 2:
        print(
            f"[STREAM] {repo_id}/{filename}: {total_size / 1024**2:.1f} MB "
            f"(range={supports_range})",
            flush=True,
        )
        _download_small_or_stream([resolved_url] + urls, dest, expected_size=total_size)
        return

    print(
        f"[RANGE] {repo_id}/{filename}: {total_size / 1024**2:.1f} MB across {MAX_WORKERS} workers",
        flush=True,
    )
    parts_dir = dest.parent / ".parts_safetensors"
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    for idx, start in enumerate(range(0, total_size, CHUNK_SIZE)):
        end = min(total_size - 1, start + CHUNK_SIZE - 1)
        chunks.append((idx, start, end, parts_dir / f"chunk_{idx:05d}.bin"))

    lock = threading.Lock()
    downloaded = 0
    t0 = time.monotonic()
    last_log = t0

    def progress_cb(delta: int) -> None:
        nonlocal downloaded, last_log
        with lock:
            downloaded = max(0, downloaded + delta)
            now = time.monotonic()
            if now - last_log >= 5.0:
                spd = downloaded / max(0.001, now - t0) / (1024**2)
                pct = 100.0 * downloaded / total_size
                print(
                    f"  {repo_id}: {downloaded / 1024**2:.1f}/{total_size / 1024**2:.1f} MB "
                    f"({pct:.1f}%) @ {spd:.2f} MB/s",
                    flush=True,
                )
                last_log = now

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = [pool.submit(_download_chunk, i, s, e, p, resolved_url, progress_cb) for i, s, e, p in chunks]
        for fut in as_completed(futs):
            fut.result()

    tmp_final = dest.with_suffix(dest.suffix + ".tmp")
    with tmp_final.open("wb") as out:
        for _, _, _, p in chunks:
            out.write(p.read_bytes())
    if tmp_final.stat().st_size != total_size:
        tmp_final.unlink(missing_ok=True)
        raise RuntimeError(f"Assembled {filename} size mismatch")
    os.replace(tmp_final, dest)
    for _, _, _, p in chunks:
        p.unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        parts_dir.rmdir()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download VisionSleuth Phase 2 local models.")
    parser.add_argument(
        "--endpoint",
        default="modelscope",
        help="Primary source: 'modelscope' (default) or HF endpoint URL.",
    )
    args = parser.parse_args()

    for spec in MODEL_SPECS:
        repo_id = str(spec["repo_id"])
        local_name = str(spec["local_name"])
        files = tuple(str(f) for f in spec["files"])  # type: ignore[union-attr]
        local_dir = MODELS_DIR / local_name
        local_dir.mkdir(parents=True, exist_ok=True)

        # Clean stale partial dirs from earlier aborted attempts
        stale_parts = local_dir / ".parts_safetensors"
        if stale_parts.is_dir():
            for p in stale_parts.iterdir():
                p.unlink(missing_ok=True)

        for fname in files:
            dest = local_dir / fname
            min_ok = 1_000_000 if fname.endswith(".safetensors") else 10
            if dest.is_file() and dest.stat().st_size >= min_ok:
                continue
            urls = _candidate_urls(repo_id, fname, args.endpoint)
            if fname.endswith(".safetensors"):
                _download_large(repo_id, fname, dest, urls)
            else:
                print(f"[FILE] {repo_id}/{fname}", flush=True)
                _download_small_or_stream(urls, dest)

        weights = local_dir / "model.safetensors"
        size_mb = weights.stat().st_size / (1024**2)
        digest = _sha256_file(weights)
        print(f"[OK] {repo_id} -> models/{local_name} weights={size_mb:.1f} MB sha256={digest}", flush=True)

    print("[CHECK] Initializing RapidOCR (ONNXRuntime CPU)...", flush=True)
    from rapidocr_onnxruntime import RapidOCR

    _ = RapidOCR()
    print("[OK] RapidOCR initialized cleanly", flush=True)
    print("\n=== ALL PHASE 2 MODELS READY ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
