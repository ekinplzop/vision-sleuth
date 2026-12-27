"""Dual-track evaluation scorers: deterministic matching + pluggable LLM-as-Judge."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from vision_sleuth.eval.loaders import EvalItem

DEFAULT_JUDGE_PROMPT_TEMPLATE = (
    "You are a strict, deterministic visual-reasoning evaluator.\n"
    "Compare the model prediction against the reference answer for the given question.\n"
    "Accept equivalent phrasing, formatting, or unit conventions that preserve exact factual meaning.\n"
    "Reject guesses, contradictions, or answers missing the requested attribute.\n\n"
    "Question: {question}\n"
    "Reference Answer: {reference}\n"
    "Model Prediction: {prediction}\n\n"
    'Respond strictly with a JSON object: {{"score": 0.0 or 1.0, "passed": true or false, "reasoning": "short reason"}}'
)

_ARTICLES_RE = re.compile(r"\b(?:a|an|the)\b")
_PUNCT_RE = re.compile(r"[^\w\s\.\-\+]")
_WS_RE = re.compile(r"\s+")
_NUM_TOKEN_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_MCQ_EXPLICIT_RE = re.compile(
    r"(?:^|\b(?:option|choice|answer)\s*(?:is|:)?\s*)[\(\[]?([A-E])[\)\]\.:]?(?:\s|$)",
    re.IGNORECASE,
)

_UNITS: dict[str, int] = {
    "zero": 0,
    "none": 0,
    "one": 1,
    "two": 2,
    "pair": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "dozen": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_SCALES: dict[str, int] = {
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
}

_NUMBER_WORDS: frozenset[str] = frozenset(_UNITS) | frozenset(_TENS) | frozenset(_SCALES) | {"and"}


def compute_prompt_sha256(prompt_template: str) -> str:
    """Compute SHA256 digest of a judge prompt template for reproducible audits."""
    return hashlib.sha256(prompt_template.encode("utf-8")).hexdigest().lower()


def normalize_text(
    text: str,
    *,
    case_sensitive: bool = False,
    strip_articles: bool = True,
) -> str:
    """Normalize text for deterministic exact-match comparison."""
    cleaned = text.strip()
    if not case_sensitive:
        cleaned = cleaned.lower()
    cleaned = cleaned.strip("\"'`")
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    cleaned = cleaned.strip(" .")
    if strip_articles:
        cleaned = _ARTICLES_RE.sub(" ", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def exact_match_score(
    prediction: str,
    reference: str,
    *,
    case_sensitive: bool = False,
    strip_articles: bool = True,
) -> float:
    """Return 1.0 if normalized prediction matches reference, else 0.0."""
    norm_pred = normalize_text(
        prediction, case_sensitive=case_sensitive, strip_articles=strip_articles
    )
    norm_ref = normalize_text(
        reference, case_sensitive=case_sensitive, strip_articles=strip_articles
    )
    return 1.0 if norm_pred == norm_ref and norm_ref != "" else 0.0


def _words_to_number(tokens: list[str]) -> float | None:
    if not tokens:
        return None
    total = 0
    current = 0
    seen_num = False
    for tok in tokens:
        if tok == "and":
            if not seen_num:
                return None
            continue
        if tok in _UNITS:
            current += _UNITS[tok]
            seen_num = True
        elif tok in _TENS:
            current += _TENS[tok]
            seen_num = True
        elif tok == "hundred":
            current = max(current, 1) * 100
            seen_num = True
        elif tok in ("thousand", "million"):
            scale = _SCALES[tok]
            total += max(current, 1) * scale
            current = 0
            seen_num = True
        else:
            break
    if not seen_num:
        return None
    return float(total + current)


def parse_number(text: str | int | float) -> float | None:
    """Parse digits or English word numbers (e.g. 'seven' -> 7.0, 'a dozen' -> 12.0)."""
    if isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return float(text)

    raw = text.strip().lower().replace("-", " ")
    if not raw:
        return None

    # Direct numeric string (including commas or trailing punctuation like "7.")
    direct = raw.strip(" .,:;!?\"'`")
    if re.fullmatch(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", direct):
        return float(direct.replace(",", ""))

    # Direct phrase of number words (e.g. "twenty one", "one hundred and five")
    plain_tokens = [tok for tok in re.findall(r"[a-z]+", raw)]
    non_filler = [tok for tok in plain_tokens if tok not in {"a", "an", "the"}]
    if non_filler and all(tok in _NUMBER_WORDS for tok in non_filler):
        val = _words_to_number(non_filler)
        if val is not None:
            return val

    # Extract embedded digits from a short answer sentence.
    digit_matches = _NUM_TOKEN_RE.findall(raw)
    if len(digit_matches) == 1:
        return float(digit_matches[0].replace(",", ""))
    if digit_matches:
        return float(digit_matches[-1].replace(",", ""))

    # Scan for a contiguous run of English number words inside a sentence.
    runs: list[list[str]] = []
    cur: list[str] = []
    for tok in plain_tokens:
        if tok in _NUMBER_WORDS and (tok != "and" or cur):
            cur.append(tok)
        else:
            if cur:
                runs.append(cur)
                cur = []
    if cur:
        runs.append(cur)

    for run in runs:
        trimmed = [t for t in run if t != "and"]
        if not trimmed:
            continue
        val = _words_to_number(run)
        if val is not None:
            return val

    return None


def numeric_match_score(
    prediction: str | int | float,
    reference: str | int | float,
    tolerance: float = 0.0,
    *,
    relative: bool = False,
) -> float:
    """Return 1.0 when parsed prediction is within tolerance of reference number."""
    pred_num = parse_number(prediction)
    ref_num = parse_number(reference)
    if pred_num is None or ref_num is None:
        if isinstance(prediction, str) and isinstance(reference, str):
            return exact_match_score(prediction, reference)
        return 0.0
    tol = abs(ref_num) * tolerance if relative else tolerance
    return 1.0 if abs(pred_num - ref_num) <= tol + 1e-12 else 0.0


def _extract_mcq_letter(text: str) -> str | None:
    stripped = text.strip()
    if len(stripped) == 1 and stripped.upper() in "ABCDE":
        return stripped.upper()
    match = _MCQ_EXPLICIT_RE.search(stripped)
    if match:
        return match.group(1).upper()
    return None


def mcq_match_score(prediction: str, reference: str, options: list[str] | None = None) -> float:
    """Match multiple-choice answers by option letter (A-E) or option text."""
    ref_letter = _extract_mcq_letter(reference)
    pred_letter = _extract_mcq_letter(prediction)
    if ref_letter is not None and pred_letter is not None:
        return 1.0 if pred_letter == ref_letter else 0.0

    if options and ref_letter is not None:
        idx = ord(ref_letter) - ord("A")
        if 0 <= idx < len(options) and exact_match_score(prediction, options[idx]) == 1.0:
            return 1.0

    return exact_match_score(prediction, reference)


class JudgeResult(BaseModel):
    """Structured output from an LLM-as-Judge evaluation call."""

    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    reasoning: str = ""
    judge_model: str
    judge_prompt_sha256: str
    raw_response: str | None = None


JudgeCallable = Callable[[str], str | dict[str, Any] | JudgeResult]


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    candidate = fence_match.group(1) if fence_match else cleaned
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not brace_match:
            return None
        try:
            parsed = json.loads(brace_match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


class LLMJudgeScorer:
    """Pluggable LLM-as-Judge scorer with frozen prompt SHA256 tracking."""

    def __init__(
        self,
        judge_fn: JudgeCallable,
        judge_model: str = "unspecified-judge",
        prompt_template: str = DEFAULT_JUDGE_PROMPT_TEMPLATE,
        pass_threshold: float = 0.5,
    ) -> None:
        self.judge_fn = judge_fn
        self.judge_model = judge_model
        self.prompt_template = prompt_template
        self.judge_prompt_sha256 = compute_prompt_sha256(prompt_template)
        self.pass_threshold = pass_threshold

    def build_prompt(self, question: str, reference: str, prediction: str) -> str:
        """Render the frozen judge prompt."""
        return self.prompt_template.format(
            question=question,
            reference=reference,
            prediction=prediction,
        )

    def score(self, question: str, reference: str, prediction: str) -> JudgeResult:
        """Invoke the configured judge callable and return a normalized JudgeResult."""
        prompt = self.build_prompt(question=question, reference=reference, prediction=prediction)
        raw = self.judge_fn(prompt)

        if isinstance(raw, JudgeResult):
            return raw.model_copy(
                update={
                    "judge_model": self.judge_model,
                    "judge_prompt_sha256": self.judge_prompt_sha256,
                }
            )

        if isinstance(raw, dict):
            payload = raw
            raw_text = json.dumps(raw, ensure_ascii=False)
        else:
            raw_text = str(raw)
            payload = _extract_json_object(raw_text)

        if payload is not None:
            raw_score = payload.get("score")
            raw_passed = payload.get("passed")
            if raw_score is None and isinstance(raw_passed, bool):
                score_val = 1.0 if raw_passed else 0.0
            else:
                score_val = float(raw_score) if raw_score is not None else 0.0
            score_val = min(max(score_val, 0.0), 1.0)
            passed_val = bool(raw_passed) if isinstance(raw_passed, bool) else score_val >= self.pass_threshold
            reasoning = str(payload.get("reasoning", ""))
            return JudgeResult(
                score=score_val,
                passed=passed_val,
                reasoning=reasoning,
                judge_model=self.judge_model,
                judge_prompt_sha256=self.judge_prompt_sha256,
                raw_response=raw_text,
            )

        upper = raw_text.strip().upper()
        score_val = 1.0 if upper.startswith(("PASS", "YES", "CORRECT", "TRUE", "1")) else 0.0
        return JudgeResult(
            score=score_val,
            passed=score_val >= self.pass_threshold,
            reasoning=raw_text.strip()[:240],
            judge_model=self.judge_model,
            judge_prompt_sha256=self.judge_prompt_sha256,
            raw_response=raw_text,
        )


ScoreMethod = Literal["exact", "numeric", "mcq", "judge"]


class ScoreResult(BaseModel):
    """Unified dual-track score record for a single benchmark item."""

    item_id: str
    score: float = Field(ge=0.0, le=1.0)
    correct: bool
    method: ScoreMethod
    prediction: str
    reference: str
    normalized_prediction: str
    normalized_reference: str
    judge_result: JudgeResult | None = None
    judge_model: str | None = None
    judge_prompt_sha256: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def score_item(
    item: EvalItem,
    prediction: str,
    judge: LLMJudgeScorer | None = None,
    *,
    use_judge_fallback: bool = False,
) -> ScoreResult:
    """Score a single prediction against an EvalItem using deterministic + optional judge tracks."""
    norm_pred = normalize_text(prediction)
    norm_ref = normalize_text(item.answer)

    if item.answer_type == "numeric":
        val = numeric_match_score(prediction, item.answer, tolerance=item.numeric_tolerance)
        pred_num = parse_number(prediction)
        ref_num = parse_number(item.answer)
        return ScoreResult(
            item_id=item.item_id,
            score=val,
            correct=val >= 1.0,
            method="numeric",
            prediction=prediction,
            reference=item.answer,
            normalized_prediction=norm_pred,
            normalized_reference=norm_ref,
            metadata={"parsed_prediction": pred_num, "parsed_reference": ref_num},
        )

    if item.answer_type == "mcq":
        val = mcq_match_score(prediction, item.answer, options=item.options)
        return ScoreResult(
            item_id=item.item_id,
            score=val,
            correct=val >= 1.0,
            method="mcq",
            prediction=prediction,
            reference=item.answer,
            normalized_prediction=norm_pred,
            normalized_reference=norm_ref,
        )

    if item.answer_type == "open" and judge is not None:
        jres = judge.score(question=item.question, reference=item.answer, prediction=prediction)
        return ScoreResult(
            item_id=item.item_id,
            score=jres.score,
            correct=jres.passed,
            method="judge",
            prediction=prediction,
            reference=item.answer,
            normalized_prediction=norm_pred,
            normalized_reference=norm_ref,
            judge_result=jres,
            judge_model=jres.judge_model,
            judge_prompt_sha256=jres.judge_prompt_sha256,
        )

    acceptable_raw = item.metadata.get("acceptable_answers")
    if isinstance(acceptable_raw, list) and acceptable_raw:
        val = max(exact_match_score(prediction, str(ref)) for ref in acceptable_raw)
    else:
        val = exact_match_score(prediction, item.answer)
    if val < 1.0 and judge is not None and use_judge_fallback:
        jres = judge.score(question=item.question, reference=item.answer, prediction=prediction)
        return ScoreResult(
            item_id=item.item_id,
            score=jres.score,
            correct=jres.passed,
            method="judge",
            prediction=prediction,
            reference=item.answer,
            normalized_prediction=norm_pred,
            normalized_reference=norm_ref,
            judge_result=jres,
            judge_model=jres.judge_model,
            judge_prompt_sha256=jres.judge_prompt_sha256,
            metadata={"exact_match_fallback": True},
        )

    return ScoreResult(
        item_id=item.item_id,
        score=val,
        correct=val >= 1.0,
        method="exact",
        prediction=prediction,
        reference=item.answer,
        normalized_prediction=norm_pred,
        normalized_reference=norm_ref,
    )


__all__ = [
    "DEFAULT_JUDGE_PROMPT_TEMPLATE",
    "JudgeCallable",
    "JudgeResult",
    "LLMJudgeScorer",
    "ScoreMethod",
    "ScoreResult",
    "compute_prompt_sha256",
    "exact_match_score",
    "mcq_match_score",
    "normalize_text",
    "numeric_match_score",
    "parse_number",
    "score_item",
]
