# VisionSleuth `v1.0.4` — Multi-Agent Independent Audit Dossier

This dossier is a self-contained handoff package designed for **multi-round, multi-agent independent verification** of VisionSleuth (`v1.0.4`). Every metric, SHA256 digest, commit hash, deviation, and known limitation below maps directly to committed files inside this repository.

---

## 1. Project Identity & Git/Release Provenance

- **Repository**: `https://github.com/ekinplzop/vision-sleuth`
- **Default Branch**: `main` (pushed & verified remotely)
- **Release Tag**: `v1.0.4` (see tag table below; supersedes `v1.0.0` `15b8ad3`, `v1.0.1` `0c0e4fa`, `v1.0.2` `07f84a5`, `v1.0.3` `56d00c8`)
- **Host / Toolchain Verified**:
  - GPU: `NVIDIA GeForce RTX 5070 Ti` (`16302.56 MB` / `15.92 GB`, Blackwell `sm_120`, capability `(12, 0)`)
  - OS / Runtime: Native Windows (`Windows-10-10.0.19045-SP0`, Python `3.12.10`)
  - Deep Learning: `torch 2.11.0+cu128` (`bfloat16`), `transformers 5.27.1`, `onnxruntime 1.32.0`, `rapidocr-onnxruntime 1.4.4`, `cv2 5.1.0`, `PIL 13.0.0`, `numpy 2.5.5` (zero PaddlePaddle, zero legacy `ms_deform_attn` compilation)
  - C++20 Toolchain: Visual Studio 2022 Community (`v17.14.13`), `MSVC 19.44.35215.0` (`cl.exe` x64), bundled `CMake` + `Ninja`, `pybind11 3.1.0`

### Verified Tag Chain (`origin` Matches Local)

| Tag | Commit SHA (Full) | Short SHA | Milestone |
| :--- | :--- | :--- | :--- |
| `phase-0` | `4214f1fa0d347c1d67650ea7d1d57f804547e7ec` | `4214f1f` | Repo skeleton, `.gitignore`, RTX 5070 Ti `sm_120` `bf16` smoke, `scripts/audit.py` |
| `phase-1` | `c03a7ec2fa33666940c46cb948ce48e037a3d274` | `c03a7ec` | 3×3 homogeneous affine provenance tree, `image_ops`, AST/subprocess sandbox |
| `phase-2` | `66aa398f74cded4d2482981c6a31394b514ca91e` | `66aa398` | GroundingDINO + SAM 2.1 + RapidOCR `ExpertPool`, L1/L2 SHA256 cache |
| `phase-3` | `f1870cc7bea940a32dca665581bb56343f296e7a` | `f1870cc` | Unified VLM providers, active state machine, `LoopGuard`, 5 real 2048px traces |
| `phase-4` | `f99586db64e9d6642416286b7ef9c0abba1fed23` | `f99586d` | 3 SHA256-locked manifests (`391` items), resumable eval, frozen Pure baselines |
| `phase-5` | `2fbb142274dcc187853cdd006a5052deedbf0762` | `2fbb142` | 6-config ablation (`2,346` runs / `0` errors), Pareto plots, `v1.0 -> v1.1` iteration |
| `phase-6` | `6f0372d86d52eee06a6ab79b024aa87302453e80` | `6f0372d` | FastAPI/SSE Workbench Phase 3 replay fix, headless Edge `0` errors, 3 PNG + GIF |
| `phase-7` | `c2b2750f813c2407a0d266a905c081692633730c` | `c2b2750` | C++20 / `pybind11` kernels (`nms`, `soft_nms`, `mask_cc`, `som_layout`) + bench |
| `phase-8` | `15b8ad33f33643dd25f27498185aa3f034d12002` | `15b8ad3` | `README.md`, `DESIGN.md`, `ARCHITECTURE_AND_INTERVIEW.md`, Linux C++20 CI |
| `v1.0.0` | `15b8ad33f33643dd25f27498185aa3f034d12002` | `15b8ad3` | Official `v1.0.0` release tag |
| `v1.0.1` | `0c0e4fa7703aa3961bd5b6ab2207f3e3dbc33332` | `0c0e4fa` | Round-1 audit fixes: sandbox attrs + base64 IPC, `.gitattributes` LF, C++20 `isfinite`/GIL, reproducible taxonomy + 18 trace samples, token double-count, live runner singleton, Pareto polish |
| `v1.0.2` | `07f84a5ae490921fc948ec05727f77978761f95e` | `07f84a5` | Round-2 audit fixes: `ast.Match` ban + alias/arg checks + C-level `sys.addaudithook`, 391-item zero-FP leakage guard, C++20 `clamp_round_int`, LF `newline="\n"` |
| `v1.0.3` | `56d00c84db77c9acd8db280af1ba3f1f67a0a0a4` | `56d00c8` | Round-3 closure: pure in-memory `<sandbox>` traceback formatting without `linecache`/`open()` under armed audit hook |
| `v1.0.4` | `HEAD` (tagged `v1.0.4`) | `v1.0.4` | Round-4 closure: clean no-torch CPU test collection, upload decompression-bomb (`413`) & format/MIME spoofing (`400`) defenses, non-blocking sync SSE live runner, grayscale `letterbox_pad_image`, Windows UTF-8 CLI smoke, `numpy.random.default_rng` audit-hook warmup, `1.0.4` version sync, and honest token-auditability wording |

---

## 2. Repository & Subsystem Map

| Path | Responsibility | Key Tests |
| :--- | :--- | :--- |
| `src/vision_sleuth/core/` | Shared types (`BBox`, `ImageOpResult`), config, VRAM monitor, `CoordinateProvenanceTree` (`3×3 float64` affine) | `tests/test_smoke.py`, `tests/test_provenance.py` |
| `src/vision_sleuth/tools/` | `image_ops.py` (`foveated_overview`, `crop_and_zoom`, `resize`, `rotate`, `letterbox_pad`, `enhance_contrast`, `draw_coord_grid`, `overlay_som`) & L1/L2 SHA256 `cache.py` (`zlib_b64_u8`) | `tests/test_image_ops.py`, `tests/test_cache.py` |
| `src/vision_sleuth/sandbox/` | AST allowlist (`ast_guard.py`), `python -I` worker (`_worker.py`), Job Object / `RLIMIT_AS` + timeout runner (`runner.py`) | `tests/test_sandbox.py` |
| `src/vision_sleuth/models/` | Local `GroundingDINO-base`, `SAM 2.1 hiera-small`, CPU `RapidOCR`, lazy `ExpertPool` | `tests/test_expert_pool.py`, `tests/test_vision_experts_gpu.py` |
| `src/vision_sleuth/providers/` | Unified VLM adapters (`openai`, `gemini`, `anthropic`, `openai_compat`, local `Qwen2.5-VL-3B-Instruct`), pricing table, `.env` loader | `tests/test_providers.py` |
| `src/vision_sleuth/agent/` | `OBSERVE -> HYPOTHESIZE -> ACT -> VERIFY -> CONCLUDE` state machine, `LoopGuard`, prompt builder, JSON tool-call repair, `TraceRecord` | `tests/test_agent_state_machine.py`, `tests/test_integration_e2e.py` |
| `src/vision_sleuth/eval/` | Manifest loader & SHA256 verifier, anti-leakage assertions, dual-track scorer, bad-case taxonomy | `tests/test_eval.py` |
| `src/vision_sleuth/server/` & `web/` | FastAPI + SSE backend (`app.py`, `replay.py`, `schemas.py`), path-traversal defense, dark-mode Canvas UI | `tests/test_server.py` |
| `cpp/` & `src/vision_sleuth/ops/` | C++20 / `pybind11` `_cpp_ops` (`nms`, `soft_nms`, `mask_connected_components`, `som_greedy_layout`) + pure Python/NumPy reference | `tests/test_cpp_ops.py` |
| `scripts/` | `check_env_5070ti.py`, `download_models.py`, `download_local_vlm.py`, `build_cpp.py`, `run_eval.py`, `audit.py` | Verified via CLI & CI |
| `benchmarks/` | Benchmark drivers (`bench_vision_tools.py`, `bench_cpp_ops.py`, `build_ablation_matrix.py`, `plot_pareto.py`), 3 SHA256 manifests, 8 result JSONs | Validated by `scripts/audit.py` |
| `docs/` | `ROADMAP.md`, `PROGRESS.md`, `DESIGN.md`, `ARCHITECTURE_AND_INTERVIEW.md`, `AUDIT_DOSSIER.md`, `assets/` | Local-path & link checked |
| `.github/workflows/ci.yml` | GitHub Actions: `cpu-audit` (`ruff`, `pytest -m "not gpu"`, `audit.py --cpu-only`) & `cpp-ops-linux` (C++20 build + alignment) | Runs on push / PR to `main` |

---

## 3. Phase 0–8 Gate Evidence Ledger

| Phase | Tag | Primary Gate Evidence (Verbatim Verified Numbers) |
| :--- | :--- | :--- |
| **Phase 0** | `phase-0` | RTX 5070 Ti `sm_120` `(12, 0)`, `torch 2.11.0+cu128`, `bf16` matmul smoke (`finite=True`, `norm=11584.0820`, `51.832 ms`), strict `.gitignore`, initial `audit.py` |
| **Phase 1** | `phase-1` | `60` random `3–5` layer transforms: `max_alg_err=2.050e-13 px`, `max_pixel_err=0.2008 px`; mask roundtrip `IoU=0.9960`, `centroid_err=0.0211 px`; sandbox `15/15` initial Gate 1 attacks (hardened to **`36/36` + C-level `sys.addaudithook`** in `v1.0.2`), infinite loop killed in `1012.2 ms`, `2/2` memory bombs caught as `MemoryError` |
| **Phase 2** | `phase-2` | All 3 local experts simultaneously resident `603.75 MB`, peak `1225.94 MB` (`1.1972 GB <= 3.5 GB`), post-unload `73.12 MB`; uncached P50/P95: GDINO `119.925/150.959 ms`, SAM2 `57.877/62.287 ms`, RapidOCR `193.86/247.052 ms`; L1/L2 hit rate `100%`, byte-equal (`L1` `100.36×`/`48.68×`/`169.61×`, `L2` `28.45×`/`12.40×`/`36.07×`) |
| **Phase 3** | `phase-3` | 5 real 2048px `AgentMode.FULL` investigations (`docs/assets/phase3_samples/*.json` + `*_evidence.png`), all `concluded` (`case_01_times_square_ocr`, `case_02_produce_counting`, `case_03_manhattan_spatial`, `case_04_bookshelf_detail`, `case_05_restaurant_spatial`) + CLI smoke |
| **Phase 4** | `phase-4` | 3 SHA256-locked manifests (`391/391` readable local images, `0` abs paths, `0` leakage); frozen `tier1_pure_768` (`86.96%` micro / `$1.1442`) & `tier1_pure_fullres` (`93.35%` micro / `$2.8623`, `0` errors) |
| **Phase 5** | `phase-5` | `6` configs × `391` items = `2,346` runs (`0` errors): `tier3_full_hybrid` v1.0 V\* **`93.72%`** (`+14.14 pp` vs 768px, `+2.62 pp` vs full-res, `-31.5%` img tok); `v1.0 -> v1.1` recovered `CountBenchQA` `91.00% -> 94.00%` (`+3.00 pp`), latency `15.31 s -> 12.79 s`, USD `-10.2%` (`V*` `93.72% -> 90.58%`); `tier4_local_only` (3B, `$0`) `28.39%` micro |
| **Phase 6** | `phase-6` | Phase 3 `TraceRecord` normalization & `/api/uploads/<image_name>` resolution fixed; HTTP smoke `200 OK`; headless Edge CDP (`1600×960`) `0` console errors / `0` JS exceptions / `0` log errors; 3 PNGs + `2.61 MB` animated GIF captured |
| **Phase 7** | `phase-7` | Compiled with MSVC `19.44` `/std:c++20 /O2 /fp:precise /W4 /EHsc` (`0` warnings, `0` errors); `14/14` exact alignment tests passed (`Soft-NMS` diff `0.0`); single-op P50 speedups `7.15×–388.58×` (`benchmarks/cpp_ops_bench.json`) |
| **Phase 8** | `phase-8`, `v1.0.0` | Final `README.md`, `docs/DESIGN.md`, `docs/ARCHITECTURE_AND_INTERVIEW.md`, Linux C++20 CI job, `14/14` relative links verified, `90 passed` (full) / `88 passed, 2 deselected` (CPU-only), `ruff` ok, strict `audit.py` **`PASS`** (`clean=True`, `0` local paths across `6` md files) |

---

## 4. Source-of-Truth Artifacts & Checksums

### 4.1 Locked Benchmark Manifests (`benchmarks/manifests/*.sha256`)

| Manifest | Source Dataset | Items | SHA256 Digest |
| :--- | :--- | ---: | :--- |
| `benchmarks/manifests/vstar_bench.jsonl` | `craigwu/vstar_bench` (full) | 191 | `c72755f9c917a61acbfaf3cbf867178daf9e4bbd27e241c39c9bd5b0ccfeeddd` |
| `benchmarks/manifests/countbench.jsonl` | `vikhyatk/CountBenchQA` (`seed=42`) | 100 | `b12cb24e7806c3bc0c835a3b504dde669c91590b08abf0152aaaea4b23d46069` |
| `benchmarks/manifests/hr_bench.jsonl` | `echo840/OCRBench` (`seed=42`, documented fallback) | 100 | `21db3f6565d622f4b6f3df5f4ab6db3a5b362a96a0274fd2d81f4989792a79c5` |

### 4.2 Committed Benchmark Result JSONs (`benchmarks/*.json`)

1. `benchmarks/vision_tools_5070ti.json` (`4,313` B) — GPU VRAM lifecycle, cold load, uncached P50/P95, L1/L2 cache speedups & byte equality.
2. `benchmarks/eval_baseline.json` (`338,757` B) — Frozen Phase 4 `tier1_pure_768` & `tier1_pure_fullres` per-item outputs.
3. `benchmarks/eval_tier2_tier3_v1.json` (`339,618` B) — `tier2_crop_only` & `tier3_full_hybrid` (v1.0) per-item outputs.
4. `benchmarks/eval_tier3_v1_1.json` (`172,426` B) — `tier3_full_hybrid_v1_1` (v1.1) per-item outputs.
5. `benchmarks/eval_tier4_local.json` (`189,389` B) — `tier4_local_only` (`Qwen/Qwen2.5-VL-3B-Instruct`, `$0`) per-item outputs.
6. `benchmarks/eval_ablation_matrix.json` (`7,166` B) — Consolidated 6-config ablation matrix & `v1.0 -> v1.1` deltas.
7. `benchmarks/eval_ablation_vstar_pareto.json` (`1,012` B) — `V* Bench` Pareto frontier summary.
8. `benchmarks/cpp_ops_bench.json` (`3,530` B) — Same-machine C++20 vs Python/NumPy single-operator timings + `end_to_end_context`.

### 4.3 Quick Cross-Check Summary Table (Verbatim from `eval_ablation_matrix.json`)

| Tier | V\* (191) | V\* Img Tok | CountBenchQA (100) | OCRBench (100) | Micro (391) | Macro | Avg Latency (ms) | Total USD | Avg Citations | Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tier1_pure_768` | 0.795812 | 494.42 | 0.94 | 0.94 | 0.869565 | 0.891937 | 6234.58 | 1.144224 | 0.000 | 0 |
| `tier1_pure_fullres` | 0.910995 | 2659.92 | 0.95 | 0.96 | 0.933504 | 0.940332 | 10562.37 | 2.862325 | 0.000 | 0 |
| `tier2_crop_only` | 0.921466 | 1435.21 | 0.95 | 0.96 | 0.938619 | 0.943822 | 13967.96 | 3.385226 | 0.895 | 0 |
| `tier3_full_hybrid` | 0.937173 | 1823.27 | 0.91 | 0.95 | 0.933504 | 0.932391 | 15309.21 | 5.491193 | 0.980 | 0 |
| `tier3_full_hybrid_v1_1` | 0.905759 | 1789.01 | 0.94 | 0.95 | 0.925831 | 0.931920 | 12794.94 | 4.929486 | 1.138 | 0 |
| `tier4_local_only` | 0.345550 | 0.00 | 0.13 | 0.32 | 0.283887 | 0.265183 | 1996.34 | 0.000000 | 0.322 | 0 |

### 4.4 C++20 Single-Operator Summary (`cpp_ops_bench.json`)

| Op | Python P50 (ms) | C++20 P50 (ms) | Speedup (P50) | `exact_match` |
| :--- | ---: | ---: | ---: | :---: |
| `nms_2000` | 1106.2167 | 2.8468 | 388.58× | `true` |
| `nms_5000` | 4955.0477 | 13.0269 | 380.37× | `true` |
| `soft_nms_gaussian_1000` | 486.1358 | 3.0798 | 157.85× | `true` |
| `soft_nms_linear_1000` | 440.2523 | 1.6150 | 272.60× | `true` |
| `mask_cc_1024x1024` | 19.8862 | 2.7808 | 7.15× | `true` |
| `som_layout_200` | 105.5970 | 0.4969 | 212.51× | `true` |
| `som_layout_500` | 736.9017 | 3.4362 | 214.46× | `true` |

### 4.5 Visual Assets (`docs/assets/`)

- Workbench: `workbench_01_ocr.png`, `workbench_02_counting.png`, `workbench_03_spatial.png`, `workbench_demo.gif` (`2.61 MB`, 9 frames at `1280×768`)
- Pareto Charts: `pareto_accuracy_vs_usd.png`, `pareto_accuracy_vs_latency.png`, `vstar_pareto/pareto_accuracy_vs_usd.png`, `vstar_pareto/pareto_accuracy_vs_latency.png`
- Taxonomy: `bad_case_taxonomy.md`
- Phase 2 Overlays: `phase2_verification/{01_dense_street,02_small_text,03_occluded_objects}_overlay.png`
- Phase 3 Real Traces + Evidence: `phase3_samples/case_0{1..5}_*.{json,_evidence.png}`
- Eval Trace Samples (`v1.0.1+`): `eval_trace_samples/` (`18` sanitized representative full Trace JSONs + `index.json`, `6` per benchmark)

---

## 5. Transparent Deviations, Bugs Caught & Honest Limitations

### 5.1 Deviations from Initial Plan

1. **Native Windows instead of WSL2**: Host did not have WSL2 installed; Python `3.12.10` + PyTorch `2.11.0+cu128` + Windows Job Object memory cap ran natively.
2. **`vikhyatk/CountBenchQA` instead of `nielsr/countbench`**: Original dataset had dead external URLs and caption text leaking the numeric answer.
3. **`echo840/OCRBench` (`seed=42`, `100` items) for `hr_bench`**: `DreamMr/HR-Bench` viewer endpoints returned `404`/`401`/empty rows during Phase 4 setup.
4. **`Qwen/Qwen2.5-VL-3B-Instruct` for `Tier 4`**: Lightweight 3B offline baseline chosen for fast RTX 5070 Ti validation; transparently demonstrates the JSON tool-calling gap (`28.39%` micro).
5. **Local commit author metadata**: Existing commits carry `VisionSleuth Dev <dev@visionsleuth.local>` (no history rewrite performed).

### 5.2 Real Bugs Caught & Fixed (Audit Checkpoints)

- `hf-xet` stalled at `0 MB` → switched to `HF_HUB_DISABLE_XET=1` + ModelScope 8-worker HTTP-Range downloader (`scripts/download_models.py`).
- `sam2.1-hiera-small` missing `preprocessor_config.json` & `video_preprocessor_config.json` → added to downloader manifest.
- `RapidOCRTool` mutated `model_version` during `.load()`, breaking cold-pool L2 cache hits → resolved eagerly via `importlib.metadata.version(...)`.
- Unanchored `models/` in `.gitignore` hid `src/vision_sleuth/models/` → anchored to `/models/`, `/data/`, `/.cache/`, `/cache/`, `/traces/`.
- `state_machine.py` initially mismatched `ExpertPool` key/mask/signature contracts → aligned in `a8cfa83` and verified with live GPU E2E test.
- OpenAI-compatible relay SSL drops (`UNEXPECTED_EOF_WHILE_READING`) → added 4-attempt retry in `openai_compat.py` and resumed all 6 tiers to `0` errors.
- `case_03_manhattan_spatial.json` sandbox traceback had local path → sanitized to `<repo>/`.
- `replay.py` compatibility gap with nested Phase 3 `TraceRecord` → normalized `root_bbox`, `#N <label>` SoM IDs, `tool_executions`, `image_tokens`, `total_estimated_usd`, and `/api/uploads/<image_name>`.
- `docs/PROGRESS.md` & `README.md` audited for zero local paths (`scripts/audit.py` enforces regex scan).

### 5.3 Honest Limitations & Open Items

1. **`v1.0 -> v1.1` prompt trade-off**: Blanket mandatory-crop rule improved `CountBenchQA` (`+3.00 pp`) and cut latency/USD (`-10.2%` USD), but over-cropped clear `V*` queries (`93.72% -> 90.58%`). Future `v2.0` should gate mandatory crops on overview uncertainty.
2. **Tier 4 3B edge gap**: `Qwen2.5-VL-3B-Instruct` proves `$0` zero-OOM execution, not competitive multi-turn planning (`+65 pp` below `Tier 3`).
3. **Amdahl's Law**: C++20 `7.15×–388.58×` speedups eliminate CPU tail stalls; they do *not* multiply end-to-end cloud-VLM turnaround (`12.79–15.31 s`) by 388×.
4. **Live server API key / GPU model weights**: Git repo excludes `.env`, `models/`, and `data/`; reviewers without weights/keys can run all CPU tests, `cpp-ops` tests (after `scripts/build_cpp.py`), `audit.py --cpu-only`, and offline Workbench Replay using `docs/assets/phase3_samples/`.
5. **Committed evaluation granularity (`per_item_index` vs token aggregates)**: All `2,346` committed `per_item_index` records in `benchmarks/eval_*.json` allow independent recomputation of accuracy, latency, USD, errors, `stop_reason`, `tools_used`, and paired McNemar p-values. Full `traces/` are gitignored; token metrics (`avg_prompt_tokens`, `avg_image_tokens`, `avg_completion_tokens`) are committed as benchmark-level aggregates backed by `18` sanitized full Trace JSON samples under `docs/assets/eval_trace_samples/`.

---

## 6. Multi-Round Multi-Agent Independent Review Playbook

Run these 4 independent reviewer roles in parallel (fresh context per agent) and collect structured `PASS / WARN / FAIL` findings with file+line citations.

### Role 1 — Security, Leakage & Anti-Cheating Auditor
- **Inspect**: `scripts/audit.py`, `src/vision_sleuth/sandbox/{ast_guard.py,_worker.py,runner.py}`, `src/vision_sleuth/server/{app.py,replay.py}`, `src/vision_sleuth/eval/`, `.gitignore`, `git log` / `git ls-files`.
- **Checks**:
  1. Confirm zero committed `.env`, API keys, `.pt`/`.safetensors`/`.onnx` weights, or real local absolute paths anywhere in tracked files.
  2. Try to break `ast_guard.py` with **new adversarial payloads** not already in `tests/test_sandbox.py` (e.g., walrus operator evasion, exception-handler `__traceback__` frame walking, lambda/comprehension import tricks, oversized AST nesting).
  3. Try to break `server/replay.py` and `server/app.py` with path traversal (`..%2f`, URL-encoded null bytes, Windows drive prefix, symlink escape, spoofed upload MIME).
  4. Verify zero prompt/tool leakage of ground-truth answers in `src/vision_sleuth/agent/` and `scripts/run_eval.py`.

### Role 2 — Geometry, GPU Experts & C++20 Numerical Correctness Auditor
- **Inspect**: `src/vision_sleuth/core/provenance.py`, `src/vision_sleuth/tools/{image_ops.py,cache.py}`, `cpp/src/ops.cpp`, `src/vision_sleuth/ops/{__init__.py,reference.py}`, `tests/{test_provenance.py,test_cpp_ops.py}`.
- **Checks**:
  1. Independently re-derive the pixel-center resize matrix, 90°/180°/270° and arbitrary rotation matrices, and letterbox composition; run **blind random stress tests** including non-square odd dimensions (`1×1`, `3×5`, `2047×1365`) and extreme downscale/upscale factors.
  2. Audit `cpp/src/ops.cpp` for UB, signed/unsigned integer overflow (`width * height` in `mask_connected_components`, `rect_overlap_area`), empty/single/degenerate `NaN`/`Inf` boxes, non-contiguous NumPy arrays, and negative coordinates in `som_greedy_layout`.
  3. Verify `mask_connected_components` diagonal connectivity (4 vs 8), holes, single-pixel islands, and full-foreground masks.
  4. Check `cache.py` atomic write behavior and cache-key collision resistance across different params/dtypes/versions.

### Role 3 — Benchmark, Statistical Integrity & Claim-vs-JSON Cross-Checker
- **Inspect**: `benchmarks/*.json`, `benchmarks/manifests/*.sha256`, `benchmarks/build_ablation_matrix.py`, `README.md`, `docs/DESIGN.md`, `docs/ARCHITECTURE_AND_INTERVIEW.md`, `docs/PROGRESS.md`, `docs/assets/bad_case_taxonomy.md`.
- **Checks**:
  1. Write a quick read-only Python verifier comparing **every single number** cited in `README.md`, `docs/DESIGN.md`, `docs/ARCHITECTURE_AND_INTERVIEW.md`, and `docs/AUDIT_DOSSIER.md` directly against `benchmarks/*.json` (flag any rounding discrepancy, swapped metric, or unsupported claim).
  2. Recompute accuracies, micro/macro averages, `v1.0 -> v1.1` deltas, latency means, USD sums, error counts, and paired McNemar p-values **directly from the `2,346` raw per-item records** inside `eval_baseline.json`, `eval_tier2_tier3_v1.json`, `eval_tier3_v1_1.json`, and `eval_tier4_local.json`, and cross-check benchmark-level token aggregates (`avg_prompt_tokens`, `avg_image_tokens`, `avg_completion_tokens`) backed by the `18` committed full Trace JSON samples under `docs/assets/eval_trace_samples/`.
  3. Verify SHA256 hashes of `benchmarks/manifests/*.jsonl` match `*.sha256` and confirm the 6 configs share **exact identical item IDs**.
  4. Audit `tier3_v1_0 -> v1_1` and `tier4_local_only` narratives for statistical humility (e.g., flag if `±3 pp` on `N=100` / `N=191` warrants a McNemar test or confidence interval note!).

### Role 4 — Full-Stack Workbench, UX & CI/Release Auditor
- **Inspect**: `src/vision_sleuth/server/`, `web/{index.html,styles.css,app.js}`, `.github/workflows/ci.yml`, `pyproject.toml`, `scripts/build_cpp.py`, `docs/assets/workbench_*.png`.
- **Checks**:
  1. Check `web/app.js` for XSS risks (`innerHTML` vs `textContent`), abort/race conditions during rapid trace switching, canvas HiDPI scaling, and broken states when `image_url` is absent.
  2. Verify `.github/workflows/ci.yml` actually passes both `cpu-audit` and `cpp-ops-linux` jobs on GitHub Actions (inspect remote checks if accessible, or review YAML strictly for missing apt packages / `pybind11` cmake lookup / `PYTHONPATH`).
  3. Visually inspect `docs/assets/workbench_01_ocr.png`, `workbench_02_counting.png`, `workbench_03_spatial.png`, and `pareto_*.png` for readability, clipping, label overlap, or misleading axes.
  4. Check `pyproject.toml` dependency completeness for clean fresh-clone installs (`pip install -e ".[dev]"` and `pip install -e ".[all,dev,cpp]"`).

### Runnable Baseline Commands for Reviewers

```bash
# Full test suite + lint + strict gate audit
python -m pytest -v
python -m ruff check src tests scripts benchmarks
python scripts/audit.py

# CPU-only CI parity
python -m pytest -m "not gpu" -v
python scripts/audit.py --cpu-only

# Rebuild & verify C++20 ops from scratch
python scripts/build_cpp.py
python -m pytest tests/test_cpp_ops.py tests/test_image_ops.py -v
```

### Ready-to-Paste Multi-Agent Review Prompt

```text
You are an independent adversarial auditor reviewing VisionSleuth v1.0.4
(https://github.com/ekinplzop/vision-sleuth).

Start by reading `docs/AUDIT_DOSSIER.md` and `docs/ROADMAP.md`.
Do NOT modify source code or weaken any test. Run read-only checks and
independent blind adversarial tests for your assigned role:
- Role 1: Security, Sandbox Escape, Path Traversal, Secret & Eval Leakage
- Role 2: 3x3 Affine Geometry, GPU Expert Cache & C++20 UB/Overflow/Parity
- Role 3: Raw-JSON Re-computation, Manifest Integrity & Doc Claim Cross-Check
- Role 4: FastAPI/SSE/Canvas XSS & UX, GitHub Actions CI & Visual Chart Audit

Output a structured report with:
1. Findings table: [Severity: CRITICAL|HIGH|MEDIUM|LOW|NOTE] [File:Line] [Issue] [Evidence] [Suggested Fix]
2. Exact commands executed and raw pass/fail results
3. Blind test cases attempted (including ones that passed)
4. Overall Verdict: APPROVE / APPROVE WITH NITS / CHANGES REQUESTED
```
