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
import hashlib
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
        display_name="CountBench",
        target_count=100,
        full_dataset=False,
        primary=BenchmarkCandidate(
            repo_id="nielsr/countbench",
            split="train",
            notes="100-image fixed-seed subset for dense counting and hallucination checks.",
        ),
        fallbacks=(
            BenchmarkCandidate(
                repo_id="vikhyatk/countbench_qa",
                split="test",
                notes="Public QA mirror fallback if primary CountBench URLs are blocked.",
            ),
        ),
        answer_type="numeric",
        description="Dense object counting with numeric exact-match evaluation.",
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


def _download_image_if_needed(
    row: dict[str, Any],
    dest_path: Path,
    timeout_s: float = 30.0,
) -> tuple[str | None, str | None]:
    """Download image URL from a dataset row if present; return (rel_path_or_none, sha256)."""
    import httpx

    url: str | None = None
    for key in ("image_url", "url", "image_path"):
        val = row.get(key)
        if isinstance(val, str) and val.startswith(("http://", "https://")):
            url = val
            break
    if url is None and isinstance(row.get("image"), dict):
        src = row["image"].get("src")
        if isinstance(src, str) and src.startswith(("http://", "https://")):
            url = src

    if url is None:
        return None, None

    if dest_path.is_file():
        data = dest_path.read_bytes()
        return dest_path.as_posix(), _sha256_bytes(data)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.content
    dest_path.write_bytes(data)
    return dest_path.as_posix(), _sha256_bytes(data)


def _row_to_eval_item(
    spec: BenchmarkSpec,
    repo_id: str,
    idx: int,
    row: dict[str, Any],
    data_dir: Path,
    skip_images: bool,
) -> EvalItem | None:
    question = (
        row.get("question")
        or row.get("text")
        or row.get("prompt")
        or row.get("query")
    )
    if spec.name == "countbench" and not question:
        noun = row.get("object") or row.get("label") or "objects"
        question = f"How many {noun} are in this image?"

    raw_answer = row.get("answer")
    if raw_answer is None:
        raw_answer = row.get("label")
    if raw_answer is None:
        raw_answer = row.get("number")
    if raw_answer is None or not question:
        return None

    item_id = str(row.get("question_id") or row.get("id") or f"{spec.name}_{idx:04d}")
    options_raw = row.get("options") or row.get("choices") or []
    options = [str(opt) for opt in options_raw] if isinstance(options_raw, list) else []
    category = str(row.get("category")) if row.get("category") is not None else None

    image_path: str | None = None
    image_sha256: str | None = None
    if not skip_images:
        ext = ".jpg"
        dest = data_dir / spec.name / f"{item_id}{ext}"
        try:
            image_path, image_sha256 = _download_image_if_needed(row, dest)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] image download failed for {item_id}: {exc}")

    return EvalItem(
        item_id=item_id,
        dataset=spec.name,
        question=str(question),
        answer=str(raw_answer),
        answer_type=spec.answer_type,  # type: ignore[arg-type]
        image_path=image_path,
        image_sha256=image_sha256,
        options=options,
        category=category,
        source_url=str(row.get("image_url") or row.get("url") or f"hf://{repo_id}"),
        metadata={
            "source_repo": repo_id,
            "full_dataset": spec.full_dataset,
        },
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
            print(f"    fallback    : {fb.repo_id} (split={fb.split}) — {fb.notes}")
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

    items: list[EvalItem] = []
    for idx, row in enumerate(rows):
        item = _row_to_eval_item(spec, chosen_repo, idx, row, data_dir, skip_images=skip_images)
        if item is not None:
            items.append(item)

    if not spec.full_dataset and len(items) > target:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(items)), target))
        items = [items[i] for i in indices]
    else:
        items = items[:target]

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
