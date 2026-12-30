"""Unit tests for Phase 4 & 5 evaluation tooling (manifests, scorers, runner, taxonomy, Pareto)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vision_sleuth.eval import (
    ABLATION_TIERS,
    ERROR_CATEGORIES,
    EvalItem,
    LLMJudgeScorer,
    ManifestIntegrityError,
    PromptLeakageError,
    SolverOutput,
    aggregate_tier_reports,
    assert_no_prompt_leakage,
    build_error_taxonomy,
    categorize_failure,
    compute_prompt_sha256,
    exact_match_score,
    load_manifest,
    load_traces_from_dir,
    numeric_match_score,
    parse_number,
    render_taxonomy_markdown,
    run_ablation_matrix,
    run_tier,
    score_item,
    write_manifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_items() -> list[EvalItem]:
    return [
        EvalItem(
            item_id="vs_001",
            dataset="vstar_bench",
            question="What color is the tie worn by the man on the left?",
            answer="B",
            answer_type="mcq",
            options=["red", "navy blue", "green", "yellow"],
            category="attribute",
        ),
        EvalItem(
            item_id="cb_002",
            dataset="countbench",
            question="How many apples are on the wooden table?",
            answer="7",
            answer_type="numeric",
            category="counting",
        ),
        EvalItem(
            item_id="hr_003",
            dataset="hr_bench",
            question="What is printed on the top road sign?",
            answer="Exit 42B",
            answer_type="exact",
            category="ocr",
        ),
        EvalItem(
            item_id="op_004",
            dataset="vstar_bench",
            question="Describe the spatial relationship between the bicycle and the bench.",
            answer="The bicycle is parked to the right of the wooden bench.",
            answer_type="open",
            category="spatial",
        ),
    ]


def _load_plot_pareto_module():
    script_path = REPO_ROOT / "benchmarks" / "plot_pareto.py"
    spec = importlib.util.spec_from_file_location("plot_pareto", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["plot_pareto"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Manifest loading & SHA256 integrity
# ---------------------------------------------------------------------------


def test_manifest_roundtrip_and_sha256_pass(tmp_path: Path) -> None:
    items = _sample_items()
    manifest_path = tmp_path / "sample.jsonl"
    sha_path = tmp_path / "sample.sha256"

    digest = write_manifest(items, manifest_path, sha_path, recorded_path="benchmarks/manifests/sample.jsonl")
    assert len(digest) == 64
    lock_text = sha_path.read_text(encoding="utf-8").strip()
    assert lock_text == f"{digest}  benchmarks/manifests/sample.jsonl"

    loaded = load_manifest(manifest_path, sha_path)
    assert len(loaded) == len(items)
    assert [it.item_id for it in loaded] == [it.item_id for it in items]
    assert loaded[1].answer == "7"


def test_manifest_tamper_detection_raises(tmp_path: Path) -> None:
    items = _sample_items()
    manifest_path = tmp_path / "sample.jsonl"
    write_manifest(items, manifest_path)

    # Tamper with a single byte.
    raw = manifest_path.read_text(encoding="utf-8")
    manifest_path.write_text(raw.replace("Exit 42B", "Exit 42C"), encoding="utf-8")

    with pytest.raises(ManifestIntegrityError, match="SHA256 mismatch"):
        load_manifest(manifest_path)


def test_manifest_missing_lock_or_corrupt_line_raises(tmp_path: Path) -> None:
    manifest_path = tmp_path / "sample.jsonl"
    write_manifest(_sample_items(), manifest_path)

    sha_path = manifest_path.with_suffix(".sha256")
    sha_path.unlink()
    with pytest.raises(ManifestIntegrityError, match="lock file missing"):
        load_manifest(manifest_path)

    sha_path.write_text("not-a-valid-line\n", encoding="utf-8")
    with pytest.raises(ManifestIntegrityError, match="Malformed SHA256"):
        load_manifest(manifest_path)

    # Valid hash over invalid JSON line must still fail cleanly.
    manifest_path.write_text("{corrupt json\n", encoding="utf-8")
    import hashlib

    bad_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    sha_path.write_text(f"{bad_digest}  {manifest_path.name}\n", encoding="utf-8")
    with pytest.raises(ManifestIntegrityError, match="Corrupt JSON"):
        load_manifest(manifest_path)


# ---------------------------------------------------------------------------
# 2. Zero-leakage assertions
# ---------------------------------------------------------------------------


def test_assert_no_prompt_leakage_passes_clean_prompt() -> None:
    item = _sample_items()[0]
    clean_prompt = (
        "You are VisionSleuth, an active visual reasoning agent. "
        "Inspect the image carefully using tools and give a concise final answer."
    )
    clean_tools = [
        "crop_and_zoom: crop a bounding box from the full-resolution image.",
        "rapid_ocr: extract visible text inside the selected region.",
    ]
    assert_no_prompt_leakage(clean_prompt, item, tool_descriptions=clean_tools)


@pytest.mark.parametrize(
    "bad_prompt",
    [
        "Hint: ground_truth is available in context.",
        "Remember the expected_answer format from metadata.",
        "Double-check the correct_option before concluding.",
        "The answer is B for this image.",
        "Visible sign says Exit 42B.",
        "Choose from: A) red B) navy blue C) green D) yellow",
    ],
)
def test_assert_no_prompt_leakage_detects_violations(bad_prompt: str) -> None:
    items = _sample_items()
    target = items[2] if "Exit 42B" in bad_prompt else items[0]
    with pytest.raises(PromptLeakageError):
        assert_no_prompt_leakage(bad_prompt, target)


def test_assert_no_prompt_leakage_checks_tool_descriptions() -> None:
    item = _sample_items()[2]
    with pytest.raises(PromptLeakageError, match=r"tool_descriptions\[0\]"):
        assert_no_prompt_leakage(
            "Clean system prompt.",
            item,
            tool_descriptions=["ocr_tool: hint gold_answer field is disabled"],
        )


@pytest.mark.parametrize("word", ["EXTRA", "high", "Crisp", "this"])
def test_assert_no_prompt_leakage_no_false_positive_on_common_ocr_words(word: str) -> None:
    from vision_sleuth.agent.prompts import get_system_prompt, get_tool_schemas
    from vision_sleuth.agent.trace import AgentMode

    ocr_item = EvalItem(
        item_id=f"ocr_{word}",
        dataset="hr_bench",
        question="Read the text in the image.",
        answer=word,
        answer_type="exact",
    )
    sys_prompt = get_system_prompt(AgentMode.FULL)
    tool_descs = [t["function"]["description"] for t in get_tool_schemas(AgentMode.FULL)]
    assert_no_prompt_leakage(sys_prompt, ocr_item, tool_descriptions=tool_descs)

    # Cued leaks must still be caught even for common words.
    with pytest.raises(PromptLeakageError):
        assert_no_prompt_leakage(f"The sign says {word}.", ocr_item)


def test_assert_no_prompt_leakage_zero_false_positives_across_all_391_manifest_items() -> None:
    from vision_sleuth.agent.prompts import get_system_prompt, get_tool_schemas
    from vision_sleuth.agent.trace import AgentMode

    manifest_dir = REPO_ROOT / "benchmarks" / "manifests"
    total_checked = 0
    for name in ("vstar_bench.jsonl", "countbench.jsonl", "hr_bench.jsonl"):
        items = load_manifest(manifest_dir / name)
        for mode in (AgentMode.PURE, AgentMode.CROP_ONLY, AgentMode.FULL):
            sys_prompt = get_system_prompt(mode)
            tool_descs = [t["function"]["description"] for t in get_tool_schemas(mode)]
            for item in items:
                assert_no_prompt_leakage(sys_prompt, item, tool_descriptions=tool_descs)
                if mode == AgentMode.FULL:
                    total_checked += 1
    assert total_checked == 391


# ---------------------------------------------------------------------------
# 3. Dual-track scorers (exact, numeric, MCQ, mock LLM-as-Judge)
# ---------------------------------------------------------------------------


def test_exact_match_and_numeric_word_parsing() -> None:
    assert exact_match_score("The Exit 42B.", "exit 42b") == 1.0
    assert exact_match_score("Exit 42C", "Exit 42B") == 0.0

    assert parse_number("seven") == 7.0
    assert parse_number("There are twenty-three ducks.") == 23.0
    assert parse_number("a dozen") == 12.0
    assert parse_number("1,024") == 1024.0

    assert numeric_match_score("seven", "7") == 1.0
    assert numeric_match_score("There are seven apples.", 7) == 1.0
    assert numeric_match_score("8", "7", tolerance=1.0) == 1.0
    assert numeric_match_score("9", "7", tolerance=1.0) == 0.0

    mcq_item = _sample_items()[0]
    assert score_item(mcq_item, "Answer: B").correct is True
    assert score_item(mcq_item, "navy blue").correct is True
    assert score_item(mcq_item, "A").correct is False


def test_mock_llm_judge_records_model_and_prompt_sha256() -> None:
    calls: list[str] = []

    def fake_judge(prompt: str) -> str:
        calls.append(prompt)
        pred_line = prompt.split("Model Prediction:", 1)[-1].lower()
        if "to the right" in pred_line or "on the right side" in pred_line:
            return '```json\n{"score": 1.0, "passed": true, "reasoning": "semantically equivalent"}\n```'
        return '{"score": 0.0, "passed": false, "reasoning": "wrong spatial relation"}'

    judge = LLMJudgeScorer(judge_fn=fake_judge, judge_model="gemini-2.5-pro-judge")
    assert len(judge.judge_prompt_sha256) == 64
    assert judge.judge_prompt_sha256 == compute_prompt_sha256(judge.prompt_template)

    open_item = _sample_items()[3]
    ok_res = score_item(open_item, "The bike sits on the right side of the bench.", judge=judge)
    assert ok_res.method == "judge"
    assert ok_res.correct is True
    assert ok_res.score == 1.0
    assert ok_res.judge_model == "gemini-2.5-pro-judge"
    assert ok_res.judge_prompt_sha256 == judge.judge_prompt_sha256

    bad_res = score_item(open_item, "The bicycle is behind the bench.", judge=judge)
    assert bad_res.correct is False
    assert bad_res.score == 0.0
    assert len(calls) == 2

    alt_judge = LLMJudgeScorer(
        judge_fn=fake_judge,
        judge_model="alt-judge",
        prompt_template="Alt prompt: {question} | {reference} | {prediction}",
    )
    assert alt_judge.judge_prompt_sha256 != judge.judge_prompt_sha256


# ---------------------------------------------------------------------------
# 4. Ablation matrix runner & aggregation
# ---------------------------------------------------------------------------


def test_ablation_matrix_runner_all_tiers(tmp_path: Path) -> None:
    items = _sample_items()
    manifest_path = tmp_path / "locked.jsonl"
    manifest_sha = write_manifest(items, manifest_path)

    judge = LLMJudgeScorer(
        judge_fn=lambda p: '{"score": 1.0, "passed": true, "reasoning": "ok"}'
        if "right" in p.split("Model Prediction:", 1)[-1].lower()
        else '{"score": 0.0, "passed": false, "reasoning": "miss"}',
        judge_model="mock-judge-v1",
    )

    tier_profiles: dict[str, dict[str, str]] = {
        "tier1_pure_768": {"vs_001": "A", "cb_002": "5", "hr_003": "Exit 40", "op_004": "left of"},
        "tier1_pure_fullres": {"vs_001": "B", "cb_002": "5", "hr_003": "Exit 40", "op_004": "left of"},
        "tier2_crop_only": {"vs_001": "B", "cb_002": "6", "hr_003": "Exit 42B", "op_004": "left of"},
        "tier3_full_hybrid": {"vs_001": "B", "cb_002": "seven", "hr_003": "Exit 42B", "op_004": "to the right"},
        "tier4_local_only": {"vs_001": "B", "cb_002": "7", "hr_003": "Exit 42B", "op_004": "behind"},
    }
    tier_costs = {
        "tier1_pure_768": 0.002,
        "tier1_pure_fullres": 0.009,
        "tier2_crop_only": 0.006,
        "tier3_full_hybrid": 0.008,
        "tier4_local_only": 0.0,
    }
    tier_latencies = {
        "tier1_pure_768": 800.0,
        "tier1_pure_fullres": 1600.0,
        "tier2_crop_only": 2400.0,
        "tier3_full_hybrid": 3200.0,
        "tier4_local_only": 4500.0,
    }

    def fake_solver(item: EvalItem, tier: str) -> SolverOutput:
        return SolverOutput(
            prediction=tier_profiles[tier][item.item_id],
            latency_ms=tier_latencies[tier],
            prompt_tokens=150,
            image_tokens=300 if tier != "tier1_pure_fullres" else 1200,
            completion_tokens=40,
            estimated_usd=tier_costs[tier],
            steps=1 if tier.startswith("tier1") else 3,
            tool_calls=[] if tier.startswith("tier1") else [{"name": "crop_and_zoom"}],
            model="mock-vlm",
            provider="mock",
        )

    out_dir = tmp_path / "runs"
    matrix = run_ablation_matrix(
        manifest_path=manifest_path,
        solver_fn=fake_solver,
        output_dir=out_dir,
        tiers=ABLATION_TIERS,
        judge=judge,
        system_prompt="You are VisionSleuth. Inspect the image and answer concisely.",
    )

    assert set(matrix.tiers.keys()) == set(ABLATION_TIERS)
    assert matrix.manifest_sha256 == manifest_sha
    assert matrix.judge_model == "mock-judge-v1"
    assert matrix.judge_prompt_sha256 == judge.judge_prompt_sha256

    assert matrix.tiers["tier1_pure_768"].accuracy == 0.0
    assert matrix.tiers["tier3_full_hybrid"].accuracy == 1.0
    assert matrix.tiers["tier4_local_only"].total_usd == 0.0

    matrix_file = out_dir / "eval_ablation_matrix.json"
    assert matrix_file.is_file()
    raw_matrix = json.loads(matrix_file.read_text(encoding="utf-8"))
    assert len(raw_matrix["comparison_table"]) == len(ABLATION_TIERS)

    for tier in ABLATION_TIERS:
        summary_file = out_dir / tier / "summary.json"
        assert summary_file.is_file()
        summary_data = json.loads(summary_file.read_text(encoding="utf-8"))
        for key in (
            "accuracy",
            "avg_latency_ms",
            "avg_tokens",
            "avg_usd",
            "total_usd",
            "per_item_index",
            "judge_model",
            "judge_prompt_sha256",
            "manifest_sha256",
        ):
            assert key in summary_data
        traces = load_traces_from_dir(out_dir / tier / "traces")
        assert len(traces) == len(items)

    # Aggregation helper works on matching manifests and rejects mismatched manifests.
    agg = aggregate_tier_reports(
        [out_dir / "tier1_pure_768" / "summary.json", out_dir / "tier3_full_hybrid" / "summary.json"],
        output_path=tmp_path / "agg.json",
    )
    assert set(agg.tiers.keys()) == {"tier1_pure_768", "tier3_full_hybrid"}
    assert (tmp_path / "agg.json").is_file()

    # Run another tier with a different manifest hash -> aggregation must fail.
    other_dir = tmp_path / "other"
    run_tier(items, "tier2_crop_only", fake_solver, other_dir, manifest_sha256="deadbeef" * 8)
    with pytest.raises(ValueError, match="mismatched manifests"):
        aggregate_tier_reports(
            [
                out_dir / "tier1_pure_768" / "summary.json",
                other_dir / "tier2_crop_only" / "summary.json",
            ]
        )


# ---------------------------------------------------------------------------
# 5. Error taxonomy & Markdown generator
# ---------------------------------------------------------------------------


def test_error_taxonomy_categorizes_all_types_and_renders_markdown() -> None:
    records = [
        {"item_id": "ok_1", "correct": True, "question": "ok?", "steps": 2},
        {
            "item_id": "e_ground",
            "correct": False,
            "tool_calls": [{"name": "grounding_dino", "output": {"boxes": []}}],
        },
        {
            "item_id": "e_sam",
            "correct": False,
            "tool_calls": [{"name": "sam2_segment", "output": {"merged": True}}],
        },
        {
            "item_id": "e_sandbox",
            "correct": False,
            "tool_calls": [{"name": "python_sandbox"}],
            "error": "TimeoutError: sandbox execution exceeded 5s",
        },
        {
            "item_id": "e_coord",
            "correct": False,
            "trace": {"note": "bbox out of bounds after affine provenance projection"},
        },
        {
            "item_id": "e_early",
            "correct": False,
            "tier": "tier3_full_hybrid",
            "steps": 1,
            "tool_calls": [],
        },
        {
            "item_id": "e_drift",
            "correct": False,
            "trace": {"event": "loop_guard triggered: repeated ROI IoU > 0.85"},
        },
        {
            "item_id": "e_count",
            "correct": False,
            "answer_type": "numeric",
            "question": "How many cars are in the parking lot?",
            "steps": 3,
            "tool_calls": [{"name": "crop_and_zoom"}],
        },
        {
            "item_id": "e_ocr",
            "correct": False,
            "question": "What text is written on the street sign?",
            "steps": 3,
            "tool_calls": [{"name": "rapid_ocr"}],
        },
        {
            "item_id": "e_other",
            "correct": False,
            "question": "Is the weather foggy?",
            "steps": 3,
            "tool_calls": [{"name": "crop_and_zoom"}],
        },
    ]

    expected = {
        "e_ground": "grounding_miss",
        "e_sam": "sam_merge",
        "e_sandbox": "sandbox_bug",
        "e_coord": "coord_misread",
        "e_early": "early_stop",
        "e_drift": "planning_drift",
        "e_count": "counting_error",
        "e_ocr": "ocr_error",
        "e_other": "other",
    }
    for rec in records[1:]:
        cat = categorize_failure(rec)
        assert cat.category == expected[rec["item_id"]]

    report = build_error_taxonomy(records)
    assert report.total_items == len(records)
    assert report.total_failures == 9
    assert set(report.counts.keys()) == set(ERROR_CATEGORIES)
    assert all(report.counts[c] == 1 for c in ERROR_CATEGORIES)

    md = render_taxonomy_markdown(report, title="Tier 3 Bad-Case Taxonomy")
    assert "# Tier 3 Bad-Case Taxonomy" in md
    assert "| Category | Count | Share (%) | Example Item IDs |" in md
    for cat in ERROR_CATEGORIES:
        assert f"`{cat}`" in md


# ---------------------------------------------------------------------------
# 6. Pareto frontier plotting & prepare_benchmarks --dry-run
# ---------------------------------------------------------------------------


def test_plot_pareto_generates_pngs_and_frontier(tmp_path: Path) -> None:
    plot_pareto = _load_plot_pareto_module()

    matrix_payload = {
        "dataset": "mock_eval",
        "tiers": {
            "tier1_pure_768": {"accuracy": 0.52, "avg_usd": 0.002, "avg_latency_ms": 900.0},
            "tier1_pure_fullres": {"accuracy": 0.61, "avg_usd": 0.012, "avg_latency_ms": 1800.0},
            "tier2_crop_only": {"accuracy": 0.66, "avg_usd": 0.006, "avg_latency_ms": 2600.0},
            "tier3_full_hybrid": {"accuracy": 0.81, "avg_usd": 0.008, "avg_latency_ms": 3400.0},
            "tier4_local_only": {"accuracy": 0.69, "avg_usd": 0.0, "avg_latency_ms": 4800.0},
        },
    }
    matrix_path = tmp_path / "matrix.json"
    matrix_path.write_text(json.dumps(matrix_payload), encoding="utf-8")

    points, dataset = plot_pareto._load_tier_points(matrix_path)
    assert dataset == "mock_eval"
    usd_frontier = plot_pareto.compute_pareto_frontier(points, "avg_usd")
    assert [p.tier for p in usd_frontier] == ["tier4_local_only", "tier3_full_hybrid"]

    usd_png, lat_png = plot_pareto.plot_pareto_charts(matrix_path, tmp_path / "charts")
    assert usd_png.name == "pareto_accuracy_vs_usd.png"
    assert lat_png.name == "pareto_accuracy_vs_latency.png"
    for png in (usd_png, lat_png):
        assert png.is_file()
        assert png.stat().st_size > 10_000
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_prepare_benchmarks_dry_run_smoke() -> None:
    script = REPO_ROOT / "scripts" / "prepare_benchmarks.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    assert proc.returncode == 0, proc.stderr
    assert "HF_HUB_DISABLE_XET=1" in proc.stdout
    assert "hf-mirror.com" in proc.stdout
    assert "vstar_bench" in proc.stdout
    assert "countbench" in proc.stdout
    assert "hr_bench" in proc.stdout
