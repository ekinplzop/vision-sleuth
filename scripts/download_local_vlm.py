"""Download Qwen2.5-VL-3B-Instruct from ModelScope (Xet-free, parallel HTTP-Range)."""

from __future__ import annotations

import argparse
import contextlib
import json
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


def _list_repo_files(repo_id: str) -> list[dict]:
    url = f"https://www.modelscope.cn/api/v1/models/{repo_id}/repo/files"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=SOCKET_TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    files = data.get("Data", {}).get("Files", [])
    return [f for f in files if f.get("Type") != "tree" and f.get("Name")]


def _download_small(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    for attempt in range(MAX_RETRIES):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=SOCKET_TIMEOUT) as resp, tmp.open("wb") as out:
                while True:
                    buf = resp.read(512 * 1024)
                    if not buf:
                        break
                    out.write(buf)
            os.replace(tmp, dest)
            return
        except Exception:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(min(4.0, 0.8 * (attempt + 1)))


def _download_chunk(idx: int, start: int, end: int, part_path: Path, url: str, progress_cb) -> int:
    expected = end - start + 1
    if part_path.is_file() and part_path.stat().st_size == expected:
        progress_cb(expected)
        return expected
    tmp = part_path.with_suffix(".tmp")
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
                with tmp.open("wb") as out:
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
            os.replace(tmp, part_path)
            return expected
        except Exception:  # noqa: BLE001
            if tmp.exists():
                with contextlib.suppress(OSError):
                    progress_cb(-tmp.stat().st_size)
                tmp.unlink(missing_ok=True)
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(min(4.0, 0.8 * (attempt + 1)))
    return 0


def _download_large(url: str, dest: Path, total_size: int) -> None:
    parts_dir = dest.parent / f".parts_{dest.name}"
    parts_dir.mkdir(parents=True, exist_ok=True)
    chunks = [
        (i, s, min(total_size - 1, s + CHUNK_SIZE - 1), parts_dir / f"chunk_{i:05d}.bin")
        for i, s in enumerate(range(0, total_size, CHUNK_SIZE))
    ]
    lock = threading.Lock()
    downloaded = 0
    t0 = time.monotonic()
    last_log = t0

    def progress_cb(delta: int) -> None:
        nonlocal downloaded, last_log
        with lock:
            downloaded = max(0, downloaded + delta)
            now = time.monotonic()
            if now - last_log >= 10.0:
                spd = downloaded / max(0.001, now - t0) / (1024**2)
                pct = 100.0 * downloaded / total_size
                print(
                    f"  {dest.name}: {downloaded / 1024**2:.1f}/{total_size / 1024**2:.1f} MB "
                    f"({pct:.1f}%) @ {spd:.2f} MB/s",
                    flush=True,
                )
                last_log = now

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futs = [pool.submit(_download_chunk, i, s, e, p, url, progress_cb) for i, s, e, p in chunks]
        for fut in as_completed(futs):
            fut.result()

    tmp_final = dest.with_suffix(dest.suffix + ".tmp")
    with tmp_final.open("wb") as out:
        for _, _, _, p in chunks:
            out.write(p.read_bytes())
    if tmp_final.stat().st_size != total_size:
        tmp_final.unlink(missing_ok=True)
        raise RuntimeError(f"Size mismatch for {dest.name}")
    os.replace(tmp_final, dest)
    for _, _, _, p in chunks:
        p.unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        parts_dir.rmdir()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local Qwen2.5-VL model from ModelScope.")
    parser.add_argument("--repo-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--local-name", default="qwen2.5-vl-3b-instruct")
    args = parser.parse_args()

    local_dir = MODELS_DIR / args.local_name
    local_dir.mkdir(parents=True, exist_ok=True)
    files = _list_repo_files(args.repo_id)
    keep = [
        f
        for f in files
        if not f["Name"].startswith(".")
        and not f["Name"].endswith((".md", ".png", ".jpg", ".gitattributes"))
    ]
    print(f"[INFO] {args.repo_id}: {len(keep)} files -> models/{args.local_name}", flush=True)

    for entry in keep:
        name = str(entry["Name"])
        size = int(entry.get("Size") or 0)
        dest = local_dir / name
        if dest.is_file() and (size == 0 or dest.stat().st_size == size):
            print(f"[SKIP] {name} ({size / 1024**2:.1f} MB)", flush=True)
            continue
        url = f"https://www.modelscope.cn/models/{args.repo_id}/resolve/master/{name}"
        print(f"[FETCH] {name} ({size / 1024**2:.1f} MB)", flush=True)
        if size >= CHUNK_SIZE * 2:
            _download_large(url, dest, size)
        else:
            _download_small(url, dest)
        print(f"[OK] {name}", flush=True)

    print(f"\n=== LOCAL VLM READY: models/{args.local_name} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
