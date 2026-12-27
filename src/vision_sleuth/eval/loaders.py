"""Benchmark manifest loading, SHA256 integrity checks, and leakage guards."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

AnswerType = Literal["exact", "numeric", "mcq", "open"]

FORBIDDEN_LEAKAGE_TOKENS: tuple[str, ...] = (
    "ground_truth",
    "gt_answer",
    "gold_answer",
    "correct_option",
    "expected_answer",
)

_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (tok, re.compile(rf"\b{re.escape(tok)}\b", re.IGNORECASE)) for tok in FORBIDDEN_LEAKAGE_TOKENS
)


class ManifestIntegrityError(RuntimeError):
    """Raised when a benchmark manifest or its SHA256 lock file is missing or tampered."""


class PromptLeakageError(ValueError):
    """Raised when evaluation answer metadata leaks into prompts or tool descriptions."""


class EvalItem(BaseModel):
    """Single locked benchmark evaluation record."""

    item_id: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer: str
    answer_type: AnswerType = "exact"
    image_path: str | None = None
    image_sha256: str | None = None
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    options: list[str] = Field(default_factory=list)
    category: str | None = None
    numeric_tolerance: float = Field(default=0.0, ge=0.0)
    source_url: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_public_payload(self) -> dict[str, Any]:
        """Return a leakage-safe subset suitable for sending to an agent/VLM."""
        return {
            "item_id": self.item_id,
            "dataset": self.dataset,
            "question": self.question,
            "image_path": self.image_path,
            "width": self.width,
            "height": self.height,
        }


def compute_file_sha256(path: str | Path) -> str:
    """Compute lowercase hexadecimal SHA256 digest of a file."""
    target = Path(path)
    if not target.is_file():
        raise ManifestIntegrityError(f"Manifest file not found: {target}")
    hasher = hashlib.sha256()
    with target.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def _parse_sha256_file(sha256_path: Path, manifest_path: Path) -> str:
    if not sha256_path.is_file():
        raise ManifestIntegrityError(f"SHA256 lock file missing: {sha256_path}")

    entries: list[tuple[str, str]] = []
    for raw_line in sha256_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ManifestIntegrityError(
                f"Malformed SHA256 line in {sha256_path.name}: {line!r}"
            )
        digest, target_name = parts[0].lower(), parts[1].lstrip("*").strip()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ManifestIntegrityError(
                f"Invalid SHA256 digest in {sha256_path.name}: {digest!r}"
            )
        entries.append((digest, target_name))

    if not entries:
        raise ManifestIntegrityError(f"SHA256 lock file is empty: {sha256_path}")

    if len(entries) == 1:
        expected_digest, recorded_name = entries[0]
        recorded_basename = Path(recorded_name.replace("\\", "/")).name
        if recorded_basename != manifest_path.name:
            raise ManifestIntegrityError(
                f"SHA256 lock file references {recorded_basename!r}, expected {manifest_path.name!r}"
            )
        return expected_digest

    for digest, recorded_name in entries:
        if Path(recorded_name.replace("\\", "/")).name == manifest_path.name:
            return digest

    raise ManifestIntegrityError(
        f"No SHA256 entry matching {manifest_path.name!r} in {sha256_path}"
    )


def verify_manifest_sha256(
    manifest_path: str | Path,
    sha256_path: str | Path | None = None,
) -> str:
    """Verify manifest SHA256 against its lock file and return the verified hex digest."""
    manifest = Path(manifest_path)
    if not manifest.is_file():
        raise ManifestIntegrityError(f"Manifest file not found: {manifest}")
    lock = Path(sha256_path) if sha256_path is not None else manifest.with_suffix(".sha256")
    expected = _parse_sha256_file(lock, manifest)
    actual = compute_file_sha256(manifest)
    if actual != expected:
        raise ManifestIntegrityError(
            f"SHA256 mismatch for {manifest.name}: expected {expected}, got {actual}"
        )
    return actual


def load_manifest(
    manifest_path: str | Path,
    sha256_path: str | Path | None = None,
) -> list[EvalItem]:
    """Load and SHA256-verify a JSONL benchmark manifest into EvalItem records."""
    manifest = Path(manifest_path)
    verify_manifest_sha256(manifest, sha256_path)

    items: list[EvalItem] = []
    seen_ids: set[str] = set()
    for lineno, raw_line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ManifestIntegrityError(
                f"Corrupt JSON on line {lineno} of {manifest.name}: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise ManifestIntegrityError(
                f"Line {lineno} of {manifest.name} must be a JSON object"
            )
        try:
            item = EvalItem.model_validate(payload)
        except ValidationError as exc:
            raise ManifestIntegrityError(
                f"Schema validation failed on line {lineno} of {manifest.name}: {exc}"
            ) from exc
        if item.item_id in seen_ids:
            raise ManifestIntegrityError(
                f"Duplicate item_id {item.item_id!r} in {manifest.name}"
            )
        seen_ids.add(item.item_id)
        items.append(item)

    return items


def write_manifest(
    items: Sequence[EvalItem],
    manifest_path: str | Path,
    sha256_path: str | Path | None = None,
    *,
    recorded_path: str | None = None,
) -> str:
    """Write deterministic LF JSONL manifest and matching `.sha256` lock file."""
    manifest = Path(manifest_path)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    lock = Path(sha256_path) if sha256_path is not None else manifest.with_suffix(".sha256")
    lock.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        json.dumps(item.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
        for item in items
    ]
    content = ("\n".join(lines) + "\n") if lines else ""
    manifest.write_bytes(content.encode("utf-8"))

    digest = compute_file_sha256(manifest)
    target_label = recorded_path if recorded_path is not None else manifest.as_posix()
    lock.write_text(f"{digest}  {target_label}\n", encoding="utf-8")
    return digest


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _check_single_text_leakage(
    text: str,
    source_name: str,
    item: EvalItem,
) -> None:
    for token, pattern in _TOKEN_PATTERNS:
        if pattern.search(text):
            raise PromptLeakageError(
                f"Forbidden leakage token {token!r} found in {source_name} for item {item.item_id}"
            )

    norm_text = _norm_ws(text)
    norm_question = _norm_ws(item.question)
    norm_options = [_norm_ws(opt) for opt in item.options if _norm_ws(opt)]

    # Check if substantive ground-truth answer text appears directly in prompt/tool docs.
    # Avoid false positives on generic single English words (e.g. "high", "this", "extra", "crisp")
    # inside static system/tool instructions while catching multi-word, numeric, or long answers.
    norm_answer = _norm_ws(item.answer)
    if norm_answer:
        in_question = norm_answer in norm_question
        in_options = any(norm_answer == opt or norm_answer in opt for opt in norm_options)
        is_distinctive = (
            (" " in norm_answer)
            or (any(ch.isdigit() for ch in norm_answer) and len(norm_answer) >= 5)
            or len(norm_answer) >= 12
        )
        if is_distinctive and not in_question and not in_options:
            answer_pat = re.compile(rf"(?<!\w){re.escape(norm_answer)}(?!\w)")
            if answer_pat.search(norm_text):
                raise PromptLeakageError(
                    f"Reference answer leaked into {source_name} for item {item.item_id}"
                )

        # For short/common answers (e.g. "7", "B", "Crisp"), look for explicit answer-cue patterns.
        cue_pat = re.compile(
            r"\b(?:answer|solution|correct(?:\s+option|\s+choice|\s+answer)?|label|truth|says|reads|printed)\b"
            r"\s*(?:is|=|:|->)?\s*['\"\(\[]?"
            + re.escape(norm_answer)
            + r"['\"\)\]]?(?!\w)",
            re.IGNORECASE,
        )
        if cue_pat.search(text):
            raise PromptLeakageError(
                f"Explicit answer cue leaked into {source_name} for item {item.item_id}"
            )

    # Check if multiple-choice option labels were injected into the system prompt / tools.
    if len(norm_options) >= 2:
        matched_opts = 0
        for opt in norm_options:
            if opt in norm_question:
                continue
            if len(opt) >= 3 and re.search(rf"(?<!\w){re.escape(opt)}(?!\w)", norm_text):
                matched_opts += 1
        if matched_opts >= 2:
            raise PromptLeakageError(
                f"Multiple option labels leaked into {source_name} for item {item.item_id}"
            )

        option_block_pat = re.compile(
            r"(?:^|[\s;])[\(\[]?[A-D][\)\]\.:]\s+\S+.*?(?:[\s;]|^)[\(\[]?[B-E][\)\]\.:]\s+\S+",
            re.DOTALL,
        )
        if option_block_pat.search(text):
            raise PromptLeakageError(
                f"Option-list formatting detected in {source_name} for item {item.item_id}"
            )


def assert_no_prompt_leakage(
    system_prompt: str,
    item: EvalItem,
    tool_descriptions: Sequence[str] | None = None,
) -> None:
    """Verify neither the system prompt nor tool descriptions leak item labels/answers."""
    _check_single_text_leakage(system_prompt, "system_prompt", item)
    if tool_descriptions:
        for idx, desc in enumerate(tool_descriptions):
            _check_single_text_leakage(desc, f"tool_descriptions[{idx}]", item)


__all__ = [
    "AnswerType",
    "EvalItem",
    "FORBIDDEN_LEAKAGE_TOKENS",
    "ManifestIntegrityError",
    "PromptLeakageError",
    "assert_no_prompt_leakage",
    "compute_file_sha256",
    "load_manifest",
    "verify_manifest_sha256",
    "write_manifest",
]
