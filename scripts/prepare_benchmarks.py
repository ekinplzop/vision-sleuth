"""Download and SHA256-lock benchmark manifests for VisionSleuth (Phase 4).

Supports:
  - vstar_bench: V* Bench (191 high-resolution images, full set)
  - countbench: CountBench (100 images, fixed random seed)
  - hr_bench: HR-Bench / public high-res OCR fallback (100 images, fixed random seed)

Environment defaults:
  - HF_HUB_DISABLE_XET=1 (avoids Xet transfer issues on mirrors/Windows)
  - Primary endpoint: https://hf-mirror.com, fallback: https://huggingface.co

Produces:
  - benchmarks/manifests/<name>.jsonl
  - benchmarks/manifests/<name>.sha256  ("<sha256>  benchmarks/manifests/<name>.jsonl")
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

# Set HF_HUB_DISABLE_XET before importing huggingface_hub.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vision_sleuth.eval.loaders import EvalItem, write_manifest  # noqa: E402

DEFAULT_ENDPOINTS: tuple[str, ...] = (
    "https://hf-mirror.com",
    "https://huggingface.co",
)


@dataclass(frozen=True)
class BenchmarkCandidate:
    """Single HuggingFace dataset candidate."""

    repo_id: str
    split: str
    notes: str = ""


@dataclass(frozen=True)
class BenchmarkSpec:
    """Specification and documented fallbacks for one locked benchmark subset."""

    name: str
    display_name: str
    target_count: int
    full_dataset: bool
    primary: BenchmarkCandidate
    fallbacks: tuple[BenchmarkCandidate, ...]
    answer_type: str
    description: str


BENCHMARK_SPECS: dict[str, BenchmarkSpec] = {
    "vstar_bench": BenchmarkSpec(
        name="vstar_bench",
        display_name="V* Bench",
        target_count=191,
        full_dataset=True,
        primary=BenchmarkCandidate(
            repo_id="craigwu/vstar_bench",
            split="test",
            notes="Full 191-image high-resolution fine-grained attribute & spatial benchmark.",
        ),
        fallbacks=(
            BenchmarkCandidate(
                repo_id="lmms-lab/MME-RealWorld",
                split="test",
                notes="Public high-res fallback if V* Bench is gated or unreachable.",
            ),
            BenchmarkCandidate(
                repo_id="xai-org/RealworldQA",
                split="test",
                notes="Secondary public visual-QA fallback.",
            ),
        ),
        answer_type="mcq",
        description="High-resolution fine-grained visual attribute and spatial reasoning.",
    ),
    "countbench": BenchmarkSpec(
        name="countbench",
        display_name="CountBenchQA",
        target_count=100,
        full_dataset=False,
        primary=BenchmarkCandidate(
            repo_id="vikhyatk/CountBenchQA",
            split="test",
            notes="100-image fixed-seed leak-free QA subset with bundled images.",
        ),
        fallbacks=(
            BenchmarkCandidate(
                repo_id="eturok/CountBenchQA",
                split="test",
                notes="Public CountBenchQA mirror fallback.",
            ),
        ),
        answer_type="numeric",
        description="Dense object counting with leak-free QA prompts and numeric exact-match.",
    ),
    "hr_bench": BenchmarkSpec(
        name="hr_bench",
        display_name="HR-Bench / High-Res OCR",
        target_count=100,
        full_dataset=False,
        primary=BenchmarkCandidate(
            repo_id="DreamMr/HR-Bench",
            split="test",
            notes="100-image fixed-seed subset for ultra-high-res details and small text.",
        ),
        fallbacks=(
            BenchmarkCandidate(
                repo_id="echo840/OCRBench",
                split="test",
                notes="Public ungated OCR benchmark fallback if HR-Bench requires approval.",
            ),
            BenchmarkCandidate(
                repo_id="lmms-lab/textvqa",
                split="validation",
                notes="Secondary public dense text-reading VQA fallback.",
            ),
        ),
        answer_type="exact",
        description="High-resolution detail & small-text OCR forensic subset.",
    ),
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def _parse_endpoints(raw: str | None) -> list[str]:
    if raw:
        return [ep.strip().rstrip("/") for ep in raw.split(",") if ep.strip()]
    env_ep = os.environ.get("HF_ENDPOINT")
    if env_ep:
        cleaned = env_ep.strip().rstrip("/")
        eps = [cleaned]
        for default_ep in DEFAULT_ENDPOINTS:
            if default_ep != cleaned:
                eps.append(default_ep)
        return eps
    return list(DEFAULT_ENDPOINTS)


def _fetch_dataset_rows_via_viewer(
    repo_id: str,
    split: str,
    endpoint: str,
    max_rows: int,
    timeout_s: float = 30.0,
) -> list[dict[str, Any]]:
    """Fetch dataset rows using the HuggingFace datasets-server HTTP API via httpx."""
    import httpx

    base = (
        "https://datasets-server.huggingface.co"
        if "huggingface.co" in endpoint
        else f"{endpoint}/datasets-server"
    )
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = min(100, max_rows)

    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        while len(rows) < max_rows:
            length = min(page_size, max_rows - len(rows))
            params = {
                "dataset": repo_id,
                "config": "default",
                "split": split,
                "offset": offset,
                "length": length,
            }
            resp = client.get(f"{base}/rows", params=params)
            if resp.status_code == 404 and endpoint != "https://huggingface.co":
                # Some mirrors do not proxy datasets-server; let caller try next endpoint.
                resp.raise_for_status()
            resp.raise_for_status()
            payload = resp.json()
            batch = payload.get("rows") or []
            if not batch:
                break
            for entry in batch:
                row = entry.get("row")
                if isinstance(row, dict):
                    rows.append(row)
            offset += len(batch)
            if len(batch) < length:
                break
    return rows


_NUM_WORDS: dict[str, str] = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
}


def _to_repo_rel_posix(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _parse_answer_variants(raw_answer: Any) -> tuple[str, list[str]]:
    if isinstance(raw_answer, list):
        variants = [str(x).strip() for x in raw_answer if str(x).strip()]
        return (variants[0] if variants else ""), variants
    s = str(raw_answer).strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                variants = [str(x).strip() for x in parsed if str(x).strip()]
                if variants:
                    return variants[0], variants
        except (ValueError, SyntaxError):
            pass
    return s, [s] if s else []


def _extract_image_urls(
    row: dict[str, Any],
    repo_id: str,
    endpoints: list[str],
) -> list[str]:
    urls: list[str] = []
    for key in ("image_url", "url", "image_path"):
        val = row.get(key)
        if isinstance(val, str) and val.startswith(("http://", "https://")):
            urls.append(val)
    img_field = row.get("image")
    if isinstance(img_field, dict):
        src = img_field.get("src")
        if isinstance(src, str) and src.startswith(("http://", "https://")):
            urls.append(src)
    elif isinstance(img_field, str) and img_field.strip():
        rel = img_field.strip().lstrip("/")
        if rel.startswith(("http://", "https://")):
            urls.append(rel)
        else:
            for ep in endpoints:
                urls.append(f"{ep.rstrip('/')}/datasets/{repo_id}/resolve/main/{rel}")
    return list(dict.fromkeys(urls))


def _download_image_if_needed(
    row: dict[str, Any],
    repo_id: str,
    endpoints: list[str],
    dest_path: Path,
    timeout_s: float = 30.0,
) -> tuple[str | None, str | None, int | None, int | None]:
    """Download image from URL or HF repo path; return (repo_rel_path, sha256, w, h)."""
    import httpx

    urls = _extract_image_urls(row, repo_id, endpoints)
    if not urls:
        return None, None, None, None

    if dest_path.is_file() and dest_path.stat().st_size > 100:
        try:
            data = dest_path.read_bytes()
            with Image.open(dest_path) as im:
                w, h = im.size
            return _to_repo_rel_posix(dest_path), _sha256_bytes(data), int(w), int(h)
        except Exception:  # noqa: BLE001
            dest_path.unlink(missing_ok=True)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    last_exc: Exception | None = None
    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        for url in urls:
            for attempt in range(2):
                try:
                    resp = client.get(url, headers={"User-Agent": "VisionSleuth/0.1"})
                    resp.raise_for_status()
                    data = resp.content
                    if len(data) < 100:
                        raise ValueError("Image payload too small")
                    dest_path.write_bytes(data)
                    with Image.open(dest_path) as im:
                        w, h = im.size
                    return _to_repo_rel_posix(dest_path), _sha256_bytes(data), int(w), int(h)
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    dest_path.unlink(missing_ok=True)
                    if attempt == 0:
                        continue
    if last_exc is not None:
        raise last_exc
    return None, None, None, None


def _row_to_eval_item(
    spec: BenchmarkSpec,
    repo_id: str,
    idx: int,
    row: dict[str, Any],
    data_dir: Path,
    endpoints: list[str],
    skip_images: bool,
) -> EvalItem | None:
    if spec.name == "countbench":
        # Strictly require the QA `question` column so captions never leak the count!
        question = row.get("question")
        if not question:
            return None
    else:
        question = (
            row.get("question")
            or row.get("text")
            or row.get("prompt")
            or row.get("query")
        )

    raw_answer = row.get("answer")
    if raw_answer is None:
        raw_answer = row.get("label")
    if raw_answer is None:
        raw_answer = row.get("number")
    if raw_answer is None or not question:
        return None

    clean_answer, acceptable_answers = _parse_answer_variants(raw_answer)
    if not clean_answer:
        return None

    q_str = str(question).strip()
    if spec.name == "countbench":
        q_low = q_str.lower()
        num_word = _NUM_WORDS.get(clean_answer)
        if num_word and re.search(rf"\b{re.escape(num_word)}\b", q_low):
            return None

    item_id = str(row.get("question_id") or row.get("id") or f"{spec.name}_{idx:04d}")
    options_raw = row.get("options") or row.get("choices") or []
    options = [str(opt) for opt in options_raw] if isinstance(options_raw, list) else []
    category = str(row.get("category")) if row.get("category") is not None else None

    image_path: str | None = None
    image_sha256: str | None = None
    width: int | None = None
    height: int | None = None
    if not skip_images:
        ext = ".jpg"
        dest = data_dir / spec.name / f"{item_id}{ext}"
        try:
            image_path, image_sha256, width, height = _download_image_if_needed(
                row, repo_id, endpoints, dest
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] image download failed for {item_id}: {exc}")
            return None
        if not image_path:
            return None

    metadata: dict[str, Any] = {
        "source_repo": repo_id,
        "full_dataset": spec.full_dataset,
    }
    if len(acceptable_answers) > 1 or spec.name == "hr_bench":
        metadata["acceptable_answers"] = acceptable_answers

    return EvalItem(
        item_id=item_id,
        dataset=spec.name,
        question=q_str,
        answer=clean_answer,
        answer_type=spec.answer_type,  # type: ignore[arg-type]
        image_path=image_path,
        image_sha256=image_sha256,
        width=width,
        height=height,
        options=options,
        category=category,
        source_url=str(row.get("image_url") or row.get("url") or f"hf://{repo_id}"),
        metadata=metadata,
    )


def _format_recorded_path(manifest_path: Path) -> str:
    try:
        return manifest_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return manifest_path.as_posix()


def _print_dry_run(specs: list[BenchmarkSpec], output_dir: Path, endpoints: list[str], seed: int) -> None:
    print("=== VisionSleuth Benchmark Preparation (DRY RUN) ===")
    print(f"HF_HUB_DISABLE_XET={os.environ.get('HF_HUB_DISABLE_XET')}")
    print(f"Endpoints (priority order): {', '.join(endpoints)}")
    print(f"Random seed: {seed}")
    print(f"Output manifest dir: {output_dir}")
    print("")
    for spec in specs:
        manifest_file = output_dir / f"{spec.name}.jsonl"
        sha_file = output_dir / f"{spec.name}.sha256"
        mode = "full" if spec.full_dataset else f"subset={spec.target_count} (seed={seed})"
        print(f"- {spec.display_name} [{spec.name}] ({mode}, answer_type={spec.answer_type})")
        print(f"    description : {spec.description}")
        print(f"    primary     : {spec.primary.repo_id} (split={spec.primary.split})")
        for fb in spec.fallbacks:
            print(f"    fallback    : {fb.repo_id} (split={fb.split}) - {fb.notes}")
        print(f"    outputs     : {manifest_file.as_posix()}, {sha_file.as_posix()}")
    print("\nNo files were downloaded or written (--dry-run).")


def prepare_one(
    spec: BenchmarkSpec,
    *,
    output_dir: Path,
    data_dir: Path,
    endpoints: list[str],
    seed: int,
    limit: int | None,
    skip_images: bool,
) -> bool:
    """Download, deterministically sample, and SHA256-lock one benchmark manifest."""
    target = limit if limit is not None else spec.target_count
    fetch_cap = target if spec.full_dataset else max(target * 2, target)
    candidates = (spec.primary, *spec.fallbacks)

    rows: list[dict[str, Any]] = []
    chosen_repo = ""
    errors: list[str] = []

    for candidate in candidates:
        for endpoint in endpoints:
            print(
                f"[{spec.name}] trying {candidate.repo_id} (split={candidate.split}) via {endpoint} ..."
            )
            try:
                rows = _fetch_dataset_rows_via_viewer(
                    repo_id=candidate.repo_id,
                    split=candidate.split,
                    endpoint=endpoint,
                    max_rows=fetch_cap,
                )
                if rows:
                    chosen_repo = candidate.repo_id
                    if candidate != spec.primary:
                        print(
                            f"[{spec.name}] NOTICE: using fallback dataset {candidate.repo_id} "
                            f"({candidate.notes})"
                        )
                    break
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{candidate.repo_id}@{endpoint}: {exc}")
                print(f"  [warn] failed: {exc}")
        if rows:
            break

    if not rows:
        print(f"[{spec.name}] ERROR: unable to fetch dataset from any endpoint or fallback.")
        for err in errors:
            print(f"  - {err}")
        return False

    # Select candidate indices deterministically BEFORE downloading images for speed.
    if not spec.full_dataset and len(rows) > target:
        rng = random.Random(seed)
        selected_indices = sorted(rng.sample(range(len(rows)), len(rows)))
    else:
        selected_indices = list(range(len(rows)))

    if spec.full_dataset:
        selected_indices = selected_indices[:target]
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [
                pool.submit(
                    _row_to_eval_item,
                    spec,
                    chosen_repo,
                    idx,
                    rows[idx],
                    data_dir,
                    endpoints,
                    skip_images,
                )
                for idx in selected_indices
            ]
            items = [it for fut in as_completed(futs) if (it := fut.result()) is not None]
    else:
        items = []
        # Deterministic sampling order; collect up to `target` valid items with local images.
        for idx in selected_indices:
            it = _row_to_eval_item(
                spec, chosen_repo, idx, rows[idx], data_dir, endpoints, skip_images
            )
            if it is not None:
                items.append(it)
            if len(items) >= target:
                break

    items.sort(key=lambda it: it.item_id)

    manifest_path = output_dir / f"{spec.name}.jsonl"
    sha_path = output_dir / f"{spec.name}.sha256"
    recorded_path = _format_recorded_path(manifest_path)
    digest = write_manifest(items, manifest_path, sha_path, recorded_path=recorded_path)
    print(
        f"[{spec.name}] wrote {len(items)} items from {chosen_repo} -> "
        f"{manifest_path.as_posix()} (sha256={digest[:16]}...)"
    )
    meta_summary = {
        "benchmark": spec.name,
        "source_repo": chosen_repo,
        "seed": seed,
        "num_items": len(items),
        "manifest_sha256": digest,
        "is_fallback": chosen_repo != spec.primary.repo_id,
    }
    print(f"[{spec.name}] metadata: {json.dumps(meta_summary)}")
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare SHA256-locked VisionSleuth benchmark manifests."
    )
    parser.add_argument(
        "--subset",
        action="append",
        choices=("all", *BENCHMARK_SPECS.keys()),
        help="Benchmark subset(s) to prepare (repeatable; default: all).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned datasets, fallbacks, endpoints, and manifest paths without downloading.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed for deterministic subset sampling (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "manifests",
        help="Directory to write <name>.jsonl and <name>.sha256 files.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "benchmarks",
        help="Directory for downloaded raw benchmark images (gitignored).",
    )
    parser.add_argument(
        "--endpoints",
        type=str,
        default=None,
        help="Comma-separated HuggingFace endpoints (default: hf-mirror.com, huggingface.co).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional override for number of items per benchmark.",
    )
    parser.add_argument(
        "--skip-images",
        action="store_true",
        help="Skip downloading image URLs (metadata-only manifest pass).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    requested = args.subset or ["all"]
    if "all" in requested:
        specs = list(BENCHMARK_SPECS.values())
    else:
        seen: set[str] = set()
        specs = []
        for name in requested:
            if name not in seen:
                specs.append(BENCHMARK_SPECS[name])
                seen.add(name)

    endpoints = _parse_endpoints(args.endpoints)

    if args.dry_run:
        _print_dry_run(specs, args.output_dir, endpoints, args.seed)
        return 0

    all_ok = True
    for spec in specs:
        ok = prepare_one(
            spec,
            output_dir=args.output_dir,
            data_dir=args.data_dir,
            endpoints=endpoints,
            seed=args.seed,
            limit=args.limit,
            skip_images=args.skip_images,
        )
        if not ok:
            all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
