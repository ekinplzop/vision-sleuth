# VisionSleuth Progress & Gate Evidence Log

> Every completed phase records its reproducible commands, raw verification output, commit/tag marker, and known notes. No local absolute paths are permitted in this document.

---

## Phase 0 — Repository Initialization & RTX 5070 Ti (`sm_120`) Verification

- **Status**: PASS
- **Tag**: `phase-0`
- **Summary**:
  - Initialized git repository with ROADMAP §2.3 directory layout, `pyproject.toml` (PEP 621 `src/` layout, `ruff` & `pytest` configs), strict `.gitignore`, minimal `README.md`, and copied `docs/ROADMAP.md`.
  - Installed Blackwell `sm_120` compatible PyTorch `cu128` stack (`torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`) into isolated `.venv` (via parallel HTTP-Range download with SHA256 verification after upstream `download.pytorch.org` dropped connections).
  - Verified NO PaddlePaddle installed and NO source-compiled `groundingdino` C++ `ms_deform_attn` extensions used.
  - Added `scripts/check_env_5070ti.py`, `scripts/audit.py`, `src/vision_sleuth/core/types.py`, `src/vision_sleuth/core/config.py`, and `tests/test_smoke.py`.

### Gate 0 Command & Raw Output

Command:
```text
python scripts/check_env_5070ti.py
```

Raw output (exit code `0`):
```text
=== VisionSleuth RTX 5070 Ti (sm_120) Environment Check ===
python: 3.12.10
[PASS] paddle/paddlepaddle not installed
torch: 2.11.0+cu128
torch.version.cuda: 12.8
gpu_name: NVIDIA GeForce RTX 5070 Ti
vram_total_gb: 15.92
device_capability: (12, 0)
bf16_matmul_smoke: finite=True norm=11584.0820 elapsed_ms=51.832 peak_vram_mb=10.88
torchvision: 0.26.0+cu128
transformers: 5.27.1
onnxruntime: 1.32.0
cv2: 5.1.0
PIL: 13.0.0
numpy: 2.5.5

=== RESULT: PASS ===
```

### Known Notes

- Running natively on Windows Python 3.12.10 (`.venv`); WSL2 is not installed on this host.
- `transformers` 5.27.1 and `cv2` 5.1.0 (`opencv-python-headless`) installed cleanly alongside `onnxruntime` 1.32.0.

---

## Phase 1 — Coordinate Provenance Tree, Image Ops & Isolated Python Sandbox

- **Status**: PASS
- **Tag**: `phase-1`
- **Summary**:
  - Implemented `src/vision_sleuth/core/provenance.py`: pixel-center-aligned `3x3 float64` homogeneous affine `TransformNode` and `CoordinateProvenanceTree` supporting `crop`, `resize`, `rotate` (exact analytic 90° multiples + arbitrary clockwise angles), `letterbox_pad`, point/bbox/polygon/mask projection, lineage lookup, and JSON serialization.
  - Implemented `src/vision_sleuth/tools/image_ops.py`: `foveated_overview`, `crop_and_zoom` (pixel & normalized coords with `max_side` cap), `resize_image`, `letterbox_pad_image`, `rotate_image`, `enhance_contrast` (LAB CLAHE + optional unsharp mask), `draw_coord_grid`, and `overlay_som` (greedy collision-avoiding Set-of-Mark ID tags).
  - Implemented `src/vision_sleuth/sandbox/`: static AST allowlist guard (`ast_guard.py`), locked-down worker (`_worker.py`), and subprocess runner (`runner.py`) with isolated `-I` execution, Windows Job Object / POSIX `RLIMIT_AS` memory limits (512 MB default), and hard timeout kill.
  - Added `tests/test_provenance.py`, `tests/test_image_ops.py`, and `tests/test_sandbox.py`.

### Gate 1 Commands & Raw Outputs

Test & lint commands:
```text
python -m pytest -v
python -m ruff check src tests scripts
```

Key results (exit code `0`):
```text
31 passed in 3.36s
All checks passed!
```

Quantitative Gate 1 measurements:
```text
provenance_60_trials: max_alg_err=2.050e-13 px, max_pixel_err=0.2008 px
mask_roundtrip: iou=0.9960, centroid_err=0.0211 px
sandbox_timeout_kill: ok=False timed_out=True elapsed_ms=1012.2
sandbox_mem_bomb_bytearray: ok=False error_type=MemoryError timed_out=False
sandbox_mem_bomb_numpy: ok=False error_type=MemoryError timed_out=False
```

Test coverage summary:
- `tests/test_provenance.py`: 60 seeded random 3–5 layer nested transforms (`crop`, `resize`, `rotate`, `letterbox_pad`), nested bbox/polygon projection & boundary clipping, binary mask back-projection, serialization roundtrip, error handling.
- `tests/test_image_ops.py`: foveated overview & `crop_and_zoom`, exact `cv2.rotate` match at 90°/180°/270°, CLAHE/unsharp & grid shape preservation, dense overlapping SoM tag collision avoidance.
- `tests/test_sandbox.py`: 15/15 security attack vectors blocked (`SandboxSecurityError`), infinite loop timeout kill, 2/2 memory bomb protections (`MemoryError`), valid OpenCV connected-components counting/area ratio and geometry distance scripts.

---

## Phase 2 — RTX 5070 Ti Local Visual Expert Toolbox & SHA256 Cache

- **Status**: PASS
- **Tag**: `phase-2`
- **Summary**:
  - Installed `rapidocr-onnxruntime==1.4.4` (CPU ONNXRuntime, zero PaddlePaddle/CUDA conflict).
  - Implemented `src/vision_sleuth/core/vram_monitor.py` (`VRAMSnapshot`, peak reset, cache clear with CPU-safe fallback) and `src/vision_sleuth/tools/cache.py` (deterministic SHA256 two-tier L1 memory LRU + L2 atomic disk JSON cache, lossless `zlib_b64_u8` mask codec).
  - Implemented `scripts/download_models.py` (ModelScope-first Xet-free parallel HTTP-Range downloader with `hf-mirror.com` / `huggingface.co` fallbacks) and downloaded/verified:
    - `IDEA-Research/grounding-dino-base` (`890.2 MB`, `sha256=5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21`)
    - `facebook/sam2.1-hiera-small` (`175.8 MB`, `sha256=0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60`)
  - Implemented pure-PyTorch HF wrappers `grounding_dino.py` (`transformers 5.27.1` `threshold` + `text_labels`, zero C++ `ms_deform_attn`), `sam2_seg.py` (`bf16` autocast + float32 CPU post-process), `rapid_ocr.py` (eager `importlib.metadata` version resolution for consistent cold/warm cache keys), and lazy-loaded `expert_pool.py` with post-cache provenance projection.
  - Added `benchmarks/bench_vision_tools.py`, `tests/test_cache.py`, `tests/test_expert_pool.py`, and `@pytest.mark.gpu` `tests/test_vision_experts_gpu.py`.
  - Fixed `.gitignore` anchoring (`/models/`, `/data/`, `/.cache/`, `/cache/`, `/traces/`) so `src/vision_sleuth/models/` is tracked cleanly while root weights/data remain ignored.

### Gate 2 Commands & Key Metrics

Commands:
```text
python benchmarks/bench_vision_tools.py
python -m pytest -v
python -m ruff check src tests scripts benchmarks
```

VRAM & performance highlights (from `benchmarks/vision_tools_5070ti.json`, `bfloat16` on `NVIDIA GeForce RTX 5070 Ti`):
- **VRAM (3 models simultaneously resident)**:
  - Resident allocated: **`603.75 MB`** (`grounding_dino`: `+463.72 MB`, `sam2`: `+140.03 MB`, `rapid_ocr`: `+0.0 MB`)
  - Peak allocated (`max_memory_allocated`): **`1225.94 MB` (`1.1972 GB`)** — meets both `<= 3.5 GB` target and `<= 5.0 GB` hard limit
  - Post-unload allocated: **`73.12 MB`**
- **Cold load + warmup**: `grounding_dino` `3585.01 ms`, `sam2` `250.13 ms`, `rapid_ocr` `394.96 ms`
- **Uncached inference latency (10 calls/tool across 3 real 2048px ROIs)**:
  - `grounding_dino`: mean `124.70 ms`, P50 **`119.93 ms`**, P95 **`150.96 ms`**
  - `sam2`: mean `58.30 ms`, P50 **`57.88 ms`**, P95 **`62.29 ms`**
  - `rapid_ocr`: mean `192.66 ms`, P50 **`193.86 ms`**, P95 **`247.05 ms`**
- **SHA256 cache verification**:
  - L1 hit rate: **`1.0` (`100%`)**, `byte_equal_l1=true` — P50 speedup: GDINO **`100.36x`**, SAM2 **`48.68x`**, OCR **`169.61x`**
  - L2 disk hit rate: **`1.0` (`100%`)**, `byte_equal_l2=true` — P50 speedup: GDINO **`28.45x`**, SAM2 **`12.40x`**, OCR **`36.07x`**
- **Visual alignment verification (inspected all 3 overlays in `docs/assets/phase2_verification/`)**:
  - `01_dense_street_overlay.png` (`2048x1365`, 48 dets / 4 segs / 1 OCR): taxis, SUVs, traffic lights, pedestrians, SAM 2.1 mask, and vertical `RADIO C` OCR box align cleanly inside the back-projected crop ROI.
  - `02_small_text_overlay.png` (`2048x1366`, 50 dets / 4 segs / 12 OCR): billboards, `RXR`/`rxrrealty.com`/`CHAMPS`/`CHASE`/`SERVICES` OCR quads, pedestrians, and car align cleanly inside the back-projected crop ROI.
  - `03_occluded_objects_overlay.png` (`2048x1536`, 14 dets / 4 segs / 1 OCR): overlapping produce bins (`bell pepper`, `cucumber`, `cabbage`) and SAM 2.1 masks/centroids align cleanly inside the back-projected crop ROI.
- **Tests & lint**: `36 passed in 10.57s` (CPU + GPU), `All checks passed!`

### Bugs Caught & Fixed During Gate 2

- `RapidOCRTool` previously mutated `model_version` from `default` to `1.4.4` only during `.load()`, causing a fresh unloaded `ExpertPool` to miss the L2 disk cache. Fixed by resolving package version eagerly via `importlib.metadata.version("rapidocr-onnxruntime")`.
- Missing `preprocessor_config.json` and `video_preprocessor_config.json` for `sam2.1-hiera-small`; added to `scripts/download_models.py`.

---

## Parallel Integration Milestone (Phase 3 / 4 / 6 Code & E2E Wiring)

- **Status**: CODE INTEGRATED & VERIFIED (tags `phase-3`..`phase-6` intentionally withheld pending live VLM Gate evidence)
- **Merged Branches**:
  - `feat/phase-3` (`27b3454` -> `414b05c`): unified REST VLM providers (`gemini`, `openai_compat`, `anthropic`, auditable `pricing.py`), active visual state machine (`OBSERVE -> HYPOTHESIZE -> ACT -> VERIFY -> CONCLUDE`), `LoopGuard`, `TraceRecord` schema, `vision-sleuth` CLI.
  - `feat/phase-4` (`967e97e` -> `99a1eb2`): `scripts/prepare_benchmarks.py`, SHA256 manifest loader, prompt-leakage guard, dual-track scorer (exact/numeric/MCQ + frozen LLM-as-Judge), 5-tier ablation matrix runner, `error_taxonomy.py`, `benchmarks/plot_pareto.py`.
  - `feat/phase-6` (`80da2af` -> `688de4e`): FastAPI + SSE backend, offline zero-cost Trace replay, dark-mode Canvas Visual Detective Workbench (`web/`), `create_default_live_runner()` wired to Phase 3 + lazy Phase 2 `ExpertPool`.
- **Cross-Phase Alignment Fixes**:
  - Aligned `src/vision_sleuth/agent/state_machine.py` with Phase 2 `ExpertPool` return schemas (`bbox_xyxy`, `iou_score`, `_meta.cache_tier`, `zlib_b64_u8` mask decoding, and `segment(..., boxes=[...])` signature).
  - Wired `ExpertPool()` into `src/vision_sleuth/cli.py` for `--mode full` (keeping `pure` and `crop_only` zero-VRAM).
  - Registered `vision-sleuth` console script and optional dependency groups in `pyproject.toml`, added `benchmarks` to `scripts/audit.py` ruff checks, and added `.github/workflows/ci.yml`.
- **Verification Outputs**:
  - `pytest -v` (CPU + RTX 5070 Ti GPU): **`78 passed in 16.62s`** (including `tests/test_integration_e2e.py::test_e2e_real_5070ti_agent_and_sse_replay` covering real GroundingDINO + SAM 2.1 + RapidOCR + Sandbox + provenance back-projection + Trace JSON + annotated PNG + SSE replay within `<= 5.0 GB` peak VRAM).
  - `pytest -m "not gpu" -q`: **`76 passed, 2 deselected in 7.77s`**.
  - `ruff check src tests scripts benchmarks`: **`All checks passed!`**.
  - `vision-sleuth --help`: exit code `0`.
  - Benchmark API reachability probe: `craigwu/vstar_bench`, `nielsr/countbench`, and `echo840/OCRBench` all reported `viewer: true` and `preview: true` on `datasets-server.huggingface.co`. (No partial manifests or synthetic scores committed.)

### Remaining Live Gate Requirements (Need API Keys in `.env` or Local VLM)

- **Gate 4**: Run `scripts/prepare_benchmarks.py` to lock full SHA256 manifests (`vstar_bench` 191, `countbench` 100, `hr_bench` 100), then execute Baseline-1 (`benchmarks/eval_baseline.json`).
- **Gate 5**: Execute all 4 ablation tiers + Tier 4 local `Qwen2.5-VL-7B` on RTX 5070 Ti, generate Pareto plots and bad-case taxonomy, iterate v1.0 -> v1.1.
- **Gate 6**: Capture 3 workbench screenshots + 1 demo GIF into `docs/assets/` using real live/replayed traces.

---

## Phase 3 — Unified Multi-Provider VLM & Active Visual State Machine

- **Status**: PASS
- **Tag**: `phase-3`
- **Summary**:
  - Verified live OpenAI-compatible relay endpoint (`VISION_SLEUTH_PROVIDER=openai`, `VISION_SLEUTH_MODEL=gpt-6.3-astra`) supporting both image input and Function Calling tool use (credentials stored strictly in gitignored `.env`, never logged or committed).
  - Added auditable relay reference entries in `src/vision_sleuth/providers/pricing.py` (`gpt-6.3-astra`, `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6-astra`) and polite exponential-backoff retries (`429/500/502/503/504`/timeout) in `src/vision_sleuth/providers/openai_compat.py`.
  - Executed **5 real 2048px complex high-resolution investigations** end-to-end in `AgentMode.FULL` (cloud planner + RTX 5070 Ti `ExpertPool` + `CoordinateProvenanceTree` + `SandboxRunner`) plus a live `vision-sleuth run` CLI smoke test.
  - Stored all 5 validated `TraceRecord` JSONs and annotated root-projected evidence PNGs in `docs/assets/phase3_samples/` (scrubbed local traceback path prefix in `case_03_manhattan_spatial.json` -> `<repo>/`).

### Gate 3 Live Results Table (`gpt-6.3-astra` + RTX 5070 Ti `ExpertPool`)

| Case | Image | Stop Reason | Steps | Citations | Tokens (p/i/c) | Est. USD | Latency (ms) | Answer Preview |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: | :--- |
| `case_01_times_square_ocr` | `small_text_signage.jpg` | `concluded` | 5 | 2 | 6599 / 2210 / 172 | $0.017003 | 28403.5 | `rxrrealty.com` and `CHAMPS` |
| `case_02_produce_counting` | `occluded_objects.jpg` | `concluded` | 5 | 1 | 6457 / 2805 / 247 | $0.017415 | 25583.5 | 15 visible red bell peppers; orange crate one shelf lower & two crates right |
| `case_03_manhattan_spatial` | `dense_street.jpg` | `concluded` | 14 | 24 | 62365 / 29835 / 1586 | $0.126541 | 139041.8 | `RADIO CITY`, yellow/orange taxis, 7 hanging traffic lights |
| `case_04_bookshelf_detail` | `sample4_storefront.jpg` | `concluded` | 6 | 2 | 8886 / 3485 / 418 | $0.022225 | 15841.6 | `COL·LECCIONS` (`COL·L / ECCI / ONS`), 10 red-spined books |
| `case_05_restaurant_spatial` | `sample5_crowd_spatial.jpg` | `concluded` | 5 | 1 | 7143 / 2805 / 215 | $0.015494 | 12703.1 | 6 black chairs with wooden legs; plates, folded napkins, glasses |

*Note: On the initial `max_steps=8` run, `case_03_manhattan_spatial` cleanly triggered `budget_max_steps` with 19 citations (proving live `LoopGuard` cutoff), then concluded cleanly with `max_steps=12` above.*

### CLI Smoke Output

```text
Answer: CHAMPS
StopReason=concluded | Mode=crop_only | Steps=4 | Citations=1 | Tokens(p/i/c)=2942/1105/78 | USD=$0.008135 | Latency=10067.0ms
```

### Visual Evidence Check

- Inspected `case_01_times_square_ocr_evidence.png`, `case_03_manhattan_spatial_evidence.png`, and `case_04_bookshelf_detail_evidence.png`: crop ROIs, GroundingDINO detections, and RapidOCR boxes align accurately onto the 2048px root frames (`rxrrealty.com`/`CHAMPS`, `RADIO CITY`/taxis/traffic lights, and `COL·LECCIONS`/10 red books).

---

## Phase 4 — Public Benchmark Manifests & Frozen Baseline-1

- **Status**: PASS
- **Tag**: `phase-4`
- **Summary**:
  - Updated `scripts/prepare_benchmarks.py` to store strictly **repo-relative** POSIX image paths, real `width`/`height`, and `image_sha256`, download all 191 `V* Bench` images concurrently, switch `CountBench` to leak-free **`vikhyatk/CountBenchQA`** (bundled images + `"How many ...?"` QA prompts with anti-leakage assertion), and unpack list answers from fallback **`echo840/OCRBench`**.
  - Updated `src/vision_sleuth/eval/scorers.py` to honor `metadata["acceptable_answers"]` for OCR exact-match variants.
  - Added resumable `scripts/run_eval.py` enforcing `assert_no_prompt_leakage()` before every item and ran **Baseline-1 (`tier1_pure_768` vs `tier1_pure_fullres`)** across all **391** locked items (`782` evaluations, **`0` errors**) on `gpt-6.3-astra`. Frozen report: `benchmarks/eval_baseline.json`.

### Locked SHA256 Manifests (`benchmarks/manifests/*.sha256`)

| Benchmark | Source Repo | Items | Local Images | Avg / Max Res | Manifest SHA256 | Notes |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| `vstar_bench` | `craigwu/vstar_bench` | 191 | 191 / 191 | `2246x1583` / `5759x2269` | `c72755f9c917a61acbfaf3cbf867178daf9e4bbd27e241c39c9bd5b0ccfeeddd` | Full official test split |
| `countbench` | `vikhyatk/CountBenchQA` | 100 | 100 / 100 | `538x427` / `1600x1500` | `b12cb24e7806c3bc0c835a3b504dde669c91590b08abf0152aaaea4b23d46069` | Seed=42; replaced `nielsr/countbench` whose captions leaked number words |
| `hr_bench` | `echo840/OCRBench` | 100 | 100 / 100 | `198x66` / `1476x390` | `21db3f6565d622f4b6f3df5f4ab6db3a5b362a96a0274fd2d81f4989792a79c5` | Seed=42 fallback (`DreamMr/HR-Bench` viewer returned 404/401/empty rows) |

### Frozen Baseline-1 Results (`gpt-6.3-astra`, Pure Cloud VLM, 0 Tools, 0 Errors)

| Tier | Benchmark | Acc (Correct / Total) | Avg Latency | Avg Tokens (p / i / c) | Avg USD / Q | Total USD |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| `tier1_pure_768` | `vstar_bench` | **79.58%** (152 / 191) | 7759.1 ms | 1863.1 / 494.4 / 40.0 | $0.003801 | $0.726004 |
| `tier1_pure_768` | `countbench` | **94.00%** (94 / 100) | 6218.2 ms | 2068.7 / 338.3 / 16.9 | $0.003669 | $0.366855 |
| `tier1_pure_768` | `hr_bench` | **94.00%** (94 / 100) | 3339.2 ms | 144.1 / 263.5 / 15.4 | $0.000514 | $0.051365 |
| **`tier1_pure_768`** | **Overall (micro / macro)** | **86.96% (340/391) / 89.19%** | **6234.6 ms** | — | **$0.002926** | **$1.144224** |
| `tier1_pure_fullres` | `vstar_bench` | **91.10%** (174 / 191) | 17218.1 ms | 5745.0 / 2659.9 / 22.1 | $0.012939 | $2.471255 |
| `tier1_pure_fullres` | `countbench` | **95.00%** (95 / 100) | 5206.8 ms | 2010.6 / 414.8 / 14.3 | $0.003380 | $0.338025 |
| `tier1_pure_fullres` | `hr_bench` | **96.00%** (96 / 100) | 3205.6 ms | 149.5 / 265.2 / 15.7 | $0.000530 | $0.053045 |
| **`tier1_pure_fullres`** | **Overall (micro / macro)** | **93.35% (365/391) / 94.03%** | **10562.4 ms** | — | **$0.007321** | **$2.862325** |

*Key insight: On ultra-high-res `V* Bench`, naive full-res raises accuracy by `+11.52 pp` over `768px` (`79.58% -> 91.10%`) at **`3.40x` cost** (`$0.726 -> $2.471`) and **`2.22x` latency** (`7.76s -> 17.22s`).*

---

## Phase 5 — Full 4-Tier Ablation Matrix, Pareto Analysis & Bad-Case Iteration (`v1.0 -> v1.1`)

- **Status**: PASS
- **Tag**: `phase-5`
- **Summary**:
  - Executed **all 4 ablation tiers (+ `v1.1` iteration)** across the **exact same 391 SHA256-locked items** (`2,346` total trace-audited evaluations, **`0` runtime errors**):
    - Cloud tiers (`gpt-6.3-astra`): `tier1_pure_768`, `tier1_pure_fullres`, `tier2_crop_only`, `tier3_full_hybrid` (v1.0), `tier3_full_hybrid_v1_1` (v1.1).
    - Local offline tier (RTX 5070 Ti `bfloat16`, **`$0.0000` API cost**): `tier4_local_only` (`Qwen/Qwen2.5-VL-3B-Instruct` + `GroundingDINO` + `SAM 2.1` + `RapidOCR` simultaneously resident!). *Note: selected `Qwen2.5-VL-3B-Instruct` pure `bf16` over 7B AWQ to run natively on Windows Blackwell `sm_120` `cu128` without fragile C++ AWQ extensions.*
  - Added `src/vision_sleuth/providers/local_qwen_vl.py`, `scripts/download_local_vlm.py`, `benchmarks/build_ablation_matrix.py`, and upgraded `openai_compat.py` retry logic to catch `httpx.TransportError` (`[SSL: UNEXPECTED_EOF_WHILE_READING]`).
  - Produced `benchmarks/eval_ablation_matrix.json`, `benchmarks/eval_ablation_vstar_pareto.json`, `docs/assets/bad_case_taxonomy.md`, and Pareto charts under `docs/assets/` and `docs/assets/vstar_pareto/`.

### Full Ablation Matrix (`benchmarks/eval_ablation_matrix.json`, Identical SHA256 Manifests, `0` Errors)

| Tier | `V* Bench` (191 full) | `V*` Img Tok | `CountBenchQA` (100) | `OCRBench` (100) | Overall Micro (391) | Overall Macro | Avg Latency | Avg USD / Q | Total USD | Avg Citations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tier1_pure_768` | **79.58%** (152/191) | 494.4 | **94.00%** (94/100) | **94.00%** (94/100) | 86.96% | 89.19% | 6.23 s | $0.002926 | $1.1442 | 0.00 |
| `tier1_pure_fullres` | **91.10%** (174/191) | 2659.9 | **95.00%** (95/100) | **96.00%** (96/100) | 93.35% | 94.03% | 10.56 s | $0.007321 | $2.8623 | 0.00 |
| `tier2_crop_only` | **92.15%** (176/191) | 1435.2 | **95.00%** (95/100) | **96.00%** (96/100) | **93.86%** | **94.38%** | 13.97 s | $0.008658 | $3.3852 | 0.89 |
| **`tier3_full_hybrid` (v1.0)** | **`93.72%`** (179/191) | **1823.3** | 91.00% (91/100) | 95.00% (95/100) | 93.35% | 93.24% | 15.31 s | $0.014044 | $5.4912 | 0.98 |
| **`tier3_full_hybrid_v1_1` (v1.1)** | 90.58% (173/191) | **1789.0** | **`94.00%`** (94/100) | 95.00% (95/100) | 92.58% | 93.19% | **12.79 s** | $0.012607 | $4.9295 | **1.14** |
| `tier4_local_only` (3B, `$0`) | 34.56% (66/191) | — | 13.00% (13/100) | 32.00% (32/100) | 28.39% | 26.52% | **2.00 s** | **$0.000000** | **$0.0000** | 0.32 |

### Key Honest Takeaways

- **Cloud-edge hybrid (`Tier 3 v1.0`) on ultra-high-res `V* Bench` (191 full)**: **`+14.14 pp`** over `768px` baseline (`79.58% -> 93.72%`) and **`+2.62 pp`** over native 4K full-res (`91.10% -> 93.72%`), while cutting **`V*` image tokens by `31.5%`** (`2659.9 -> 1823.3`), matching native 4K latency (`16.99s` vs `17.22s`), and attaching pixel-grounded citations.
- **`v1.0 -> v1.1` Bad-Case iteration trade-off** (full breakdown in `docs/assets/bad_case_taxonomy.md`): replacing blind OpenCV blob-counting heuristics with SoM-guided `detect_objects` recovered **`CountBenchQA` `+3.00 pp`** (`91.00% -> 94.00%`), cut `CountBenchQA` latency by **`-52.3%`** (`18.60s -> 8.88s`), and reduced overall `Tier 3` USD cost by **`-10.2%`** (`$5.49 -> $4.93`); however, the blanket anti-early-stop rule forced extra crops on already-clear `V* Bench` items and shifted `V*` from `93.72% -> 90.58%`. Best-of-breed takeaway for production: keep the SoM counting rule while relaxing the mandatory crop rule on high-confidence overview queries.
- **Offline edge reality (`Tier 4`, RTX 5070 Ti `Qwen2.5-VL-3B-Instruct`)**: ran cleanly with zero OOM at **`$0.0000` API cost** (`0.71s/q` on `V* Bench`), but the 3B model struggled to emit reliable multi-turn JSON tool calls (`28.39%` micro acc), empirically quantifying why cloud-edge hybrid (`Tier 3`) delivers a **`+65 pp`** advantage over a tiny 3B offline planner.

---

## Phase 6 — Visual Detective Workbench Verification & Demo Assets (`tag: phase-6`)

### Completed

- **Backend Replay Compatibility (`src/vision_sleuth/server/replay.py`, `src/vision_sleuth/server/app.py`)**:
  - Extended `_extract_bbox_dict()` to normalize Phase 3 `Citation` dicts (`root_bbox` / `source_bbox`, `root_polygon`, `kind`, `source_node_id`) and auto-extract `som_id` from `#N <label>` detection labels while keeping full backward compatibility with flat/legacy trace formats.
  - Extended `_normalize_step()` and `normalize_trace()` to extract Phase 3 `tool_executions` summaries/args/`sandbox_code`/`sandbox_stdout`, `image_tokens`, `total_prompt_tokens + total_image_tokens + total_completion_tokens`, `total_estimated_usd`, and safely resolve `image_name` -> `/api/uploads/<image_name>` via `TraceStore(traces_dir, uploads_dir=...)`.
  - Normalized live SSE `step` events through `_normalize_step()` in `create_default_live_runner()`.
- **Frontend Workbench Polish (`web/app.js`, `web/index.html`, `web/styles.css`)**:
  - Added deep-link URL query parameters (`?trace=`, `autoplay=1`, `fast=1`, `step=<N>`, `open_sandbox=1`) and full-opacity display of all citations after replay completion (unless a specific step is focused).
  - Compacted long SoM detection pill labels (showing crisp score pills next to numbered purple `#N` badges), added inline SVG favicon (zero `404`), and enabled `color-scheme: dark` with wrapped sandbox code/stdout output.
- **Tests (`tests/test_server.py`)**:
  - Added `test_phase3_trace_record_normalization_and_image_resolution` covering real Phase 3 `TraceRecord` normalization, `/api/uploads/<image_name>` resolution, SoM extraction, sandbox output, and SSE replay.

### Gate 6 Verification Evidence

- **HTTP Smoke (`uvicorn vision_sleuth.server.app:app` serving `docs/assets/phase3_samples` + `data/phase3_samples`)**:
  - `GET /api/health` -> `200 OK`, `cuda_available: true`, `NVIDIA GeForce RTX 5070 Ti` (`0.00 / 15.92 GB`).
  - `GET /api/traces` -> `200 OK`, all `5` Phase 3 traces listed with resolved `/api/uploads/<image_name>` URLs (`case_01_times_square_ocr`: `5` steps / `8,981` tok / `$0.0170`; `case_02_produce_counting`: `5` steps / `9,509` tok / `$0.0174`; `case_03_manhattan_spatial`: `14` steps / `93,786` tok / `$0.1265`; `case_04_bookshelf_detail`: `6` steps / `12,789` tok / `$0.0222`; `case_05_restaurant_spatial`: `5` steps / `10,163` tok / `$0.0155`).
  - `GET /api/uploads/dense_street.jpg` -> `200 OK` (`678,507` bytes).
  - `POST /api/investigate/stream` (`mode="replay"`, `trace_id="case_01_times_square_ocr"`) -> `7` SSE events (`meta` .. `done`).
- **Headless Edge CDP Verification (`1600×960`)**:
  - `Console errors: 0`, `JS exceptions: 0`, `Log errors: 0` (including zero network 404s).
- **Captured Demo Assets (`docs/assets/`)**:
  - `docs/assets/workbench_01_ocr.png` (`808,984` bytes): Times Square 2048px signage OCR replay (`crop_1` RXR + `crop_2` CHAMPS).
  - `docs/assets/workbench_02_counting.png` (`1,226,842` bytes): Produce crate counting replay with expanded Python Sandbox Verification (`[5, 5, 5] 15`).
  - `docs/assets/workbench_03_spatial.png` (`900,712` bytes): 14-step Manhattan intersection replay with Step `#9` focused (7 GroundingDINO detections + SoM badges `#1`–`#7` + dimmed ancestor zoom ROIs).
  - `docs/assets/workbench_demo.gif` (`2.61 MB`, `9` frames at `1280×768`): animated step-by-step replay of `case_03_manhattan_spatial` with bidirectional step/citation highlighting.
- **Note**: Demo images remain verified locally under gitignored `data/phase3_samples/`; screenshots and GIF are self-contained under `docs/assets/`.

## Phase 7 — C++20 / `pybind11` Geometry & Annotation Acceleration Kernels (`tag: phase-7`)

### Toolchain Discovery & Build

- Discovered pre-installed **Visual Studio 2022 Community (`v17.14.13`)** providing **`MSVC 19.44.35215.0` (`cl.exe` x64)**, bundled **`CMake`**, and **`Ninja`** (no extra VS installer download required).
- Installed `pybind11==3.1.0` into `.venv` and added optional dependency group `cpp` in `pyproject.toml`; updated `.gitignore` to ignore `cpp/build/`, `*.pyd`, and `*.so`.
- Implemented modern C++20 extension (`cpp/include/vision_sleuth/ops.hpp`, `cpp/src/ops.cpp`, `cpp/CMakeLists.txt`) and cross-platform build helper (`scripts/build_cpp.py`), compiled with `/std:c++20 /O2 /fp:precise /W4 /EHsc` (**0 warnings, 0 errors**) producing `src/vision_sleuth/ops/_cpp_ops.cp312-win_amd64.pyd`.
- Added pure Python/NumPy reference (`src/vision_sleuth/ops/reference.py`), unified dispatch (`src/vision_sleuth/ops/__init__.py` with `HAS_CPP_OPS` and `backend="auto"|"cpp"|"python"`), and wired `src/vision_sleuth/tools/image_ops.py::overlay_som()` to `som_greedy_layout(..., backend="auto")`.

### Gate 7 Alignment & Same-Machine Benchmark (`benchmarks/cpp_ops_bench.json`)

- **Numerical / Output Alignment (`tests/test_cpp_ops.py` + `tests/test_image_ops.py`)**: `14 passed in 1.59s` — **100% exact match** between C++20 and Python/NumPy across `nms` (empty, single, zero-area, ties, `N=1000`), `soft_nms` (`gaussian` & `linear`, `N=500`, `max_diff <= 1e-12`), `mask_connected_components` (`512×512` & `1024×1024`, `4`- and `8`-connectivity), `som_greedy_layout` (`N=300` clustered), and `overlay_som()` end-to-end.

| Operator | Python P50 (ms) | C++20 P50 (ms) | Speedup (P50) | Exact Match |
| :--- | ---: | ---: | ---: | :---: |
| `nms_2000` (`N=2000`, kept `1450`) | 1106.2167 | **2.8468** | **388.58×** | `True` |
| `nms_5000` (`N=5000`, kept `2879`) | 4955.0477 | **13.0269** | **380.37×** | `True` |
| `soft_nms_gaussian_1000` (`N=1000`, kept `952`) | 486.1358 | **3.0798** | **157.85×** | `True` (`diff=0.0`) |
| `soft_nms_linear_1000` (`N=1000`, kept `948`) | 440.2523 | **1.6150** | **272.60×** | `True` (`diff=0.0`) |
| `mask_cc_1024x1024` (`8`-conn, `min_area=64`, kept `11`)* | 19.8862 | **2.7808** | **7.15×** | `True` |
| `som_layout_200` (`N=200` clustered) | 105.5970 | **0.4969** | **212.51×** | `True` |
| `som_layout_500` (`N=500` clustered) | 736.9017 | **3.4362** | **214.46×** | `True` |

*\*Note: `mask_cc_1024x1024` Python reference already uses C++-backed `cv2.connectedComponentsWithStats` + vectorized NumPy perimeter; the fused Union-Find + geometry pass still delivers `7.15×`.*

- **Honest End-to-End Context**: While single-operator CPU geometry/layout speedups are `7.15×–388.58×`, their share of local GPU expert inference (`GroundingDINO` P50 `119.925 ms`, `SAM 2.1` P50 `57.877 ms`, `RapidOCR` P50 `193.86 ms`) and full multi-turn cloud-VLM latency (`Tier 3 v1.0` `15.31 s`, `v1.1` `12.79 s`) is small. These kernels primarily eliminate worst-case CPU tail latency during dense proposal filtering, mask cleanup, and crowded SoM rendering.

---

## Phase 8 — Final Documentation, Design Whitepaper, Interview Playbook & `v1.0.0` Release (`tag: phase-8`, `tag: v1.0.0`)

### Completed

- **`README.md`**: complete project overview with embedded Workbench demo GIF + 3 screenshots, Mermaid architecture flowchart, verbatim 4-tier (+ `v1.1`) ablation matrix (`benchmarks/eval_ablation_matrix.json`, `2,346` runs / `0` errors), all 4 Pareto frontier charts, RTX 5070 Ti visual expert & cache table (`benchmarks/vision_tools_5070ti.json`), C++20 / `pybind11` acceleration table (`benchmarks/cpp_ops_bench.json`), reproducible CLI/Workbench/eval commands, documentation index, and honest limitations.
- **`docs/DESIGN.md`**: full system design whitepaper covering foveated vision policy, exact 3×3 homogeneous affine Coordinate Provenance Tree derivations (including pixel-center `0.5*(s-1)` resize, right-angle & arbitrary rotation, letterbox pad, inverse/mask projection), Blackwell `sm_120` cloud-edge VRAM budget, 3-layer sandbox security model, `LoopGuard` state machine, C++20 kernel algorithms, and anti-leakage eval / Workbench replay architecture.
- **`docs/ARCHITECTURE_AND_INTERVIEW.md`**: 3 paste-ready resume project descriptions (AI Agent / CV & Systems / Full-Stack concise) + 20 deep-dive technical interview Q&As grounded in real benchmark numbers and debugging stories from this repository.
- **`.github/workflows/ci.yml`**: retained `cpu-audit` job and added `cpp-ops-linux` job to build and verify C++20 `pybind11` ops + exact alignment tests on Linux CI.

### Gate 8 Release Readiness

- All relative markdown links and image embeds verified on disk.
- Full test suite (`pytest -v`), CPU-only parity (`pytest -m "not gpu" -v`), `ruff check src tests scripts benchmarks`, and `scripts/audit.py` (`0` local paths across `6` markdown files, `0` leakage, `3` locked manifests verified, `8` benchmark JSONs valid) passed.
- Tagged `phase-8` and `v1.0.0`.

---

## Release `v1.0.1` — Independent Audit Hardening & Polish

Resolved all findings from independent multi-agent adversarial review of `4ae3806` (`v1.0.0`):

1. **[CRITICAL] Sandbox escape hardening** (`src/vision_sleuth/sandbox/{ast_guard.py,_worker.py,runner.py}`, `tests/test_sandbox.py`):
   - Enforced `FORBIDDEN_NAMES` on `ast.Attribute` and `ast.ImportFrom` (blocking `PIL.Image.os.spawnv`, `from PIL.Image import os`, `PIL.Image.io.FileIO`, `PIL.Image.os.startfile`), expanded `FORBIDDEN_ATTR_CALLS` (`fromregex`, `savez`, `savez_compressed`, `FileStorage`, `VideoCapture`, `VideoWriter`, `haveImageReader`, `format`, `format_map`, `FileIO`, `startfile`, `spawn*`/`exec*`/`popen*`).
   - Switched sandbox image transfer to **in-memory base64 over stdin JSON** (`cv2.imdecode`), removing host filesystem paths from worker IPC.
   - Enabled `use_last_error=True` in `_WinJobObject` and strictly validated `OpenProcess` / `AssignProcessToJobObject` return values (killing the subprocess if assignment fails).
   - Added 13 blind adversarial attack tests (`28/28` total security attack payloads blocked).
2. **[HIGH] Cross-platform LF manifest integrity** (`.gitattributes`): locked `* text=auto eol=lf` (including `*.jsonl`, `*.sha256`, `*.json`, code, markdown, YAML) so Windows `core.autocrlf=true` clones pass `scripts/audit.py`.
3. **[HIGH] C++20 strict weak ordering & GIL release** (`cpp/src/ops.cpp`, `src/vision_sleuth/ops/reference.py`, `tests/test_cpp_ops.py`): validated `std::isfinite` on all box/score/threshold inputs and `tag_sizes >= 0` in both C++20 and Python reference; added `py::gil_scoped_release` around pure C++ compute blocks; rebuilt `_cpp_ops` (`0` warnings, `0` errors) and added `NaN`/`+Inf`/`-Inf` regression tests.
4. **[HIGH] Reproducible taxonomy without `/traces/` & audit trace samples** (`scripts/run_eval.py`, `benchmarks/build_ablation_matrix.py`, `benchmarks/eval_*.json`, `docs/assets/eval_trace_samples/`):
   - Backfilled `stop_reason` + `tools_used` into all `2,346` `per_item_index` entries across the 4 `eval_*.json` files (zero numeric/correctness fields altered) and updated `build_ablation_matrix.py` to classify failures without requiring local `traces/eval/`.
   - Fixed the unclosed backtick truncation bug in `docs/assets/bad_case_taxonomy.md`.
   - Exported `18` representative sanitized full Trace JSON samples (`6` per benchmark: wins, `v1.1` recoveries, `v1.0` failure, `tier4_local_only`) + `index.json`.
5. **[MEDIUM/LOW] Token口径, Live Runner, Leakage Guard, Pareto Charts & Docs**:
   - Fixed `image_tokens` double-counting in `server/replay.py`, `server/app.py`, and `eval/runner.py`.
   - Fixed `create_default_live_runner()` to honor `request.provider`, `request.model`, `request.max_steps` and reuse a thread-safe lazy `ExpertPool` singleton.
   - Fixed `eval/loaders.py::assert_no_prompt_leakage()` false positives on generic English OCR words (`EXTRA`/`high`/`Crisp`/`this`) while tightening cued leak detection (`says`/`reads`/`printed`); added `scripts/run_eval.py` to `scripts/audit.py` leakage scan.
   - Tuned chart-specific annotation offsets in `benchmarks/plot_pareto.py` and regenerated all 4 Pareto PNGs with zero label overlap.
   - Aligned `docs/DESIGN.md` (`segment_region`, `rotate_image`, `cv2.INTER_LINEAR`), `README.md` (`torch cu128` Quickstart), `docs/ARCHITECTURE_AND_INTERVIEW.md` (generic resume phrasing), paired McNemar exact p-values, and dataset resolution distributions.

---

## Release `v1.0.2` — Second-Round Audit Closure

Closed all 4 remaining second-round adversarial audit items:

1. **[CRITICAL] Sandbox sealing (`ast.Match` ban + alias/arg/keyword checks + C-level `sys.addaudithook`)** (`src/vision_sleuth/sandbox/{ast_guard.py,_worker.py}`, `tests/test_sandbox.py`):
   - Added `mro`, `bltns`, `enum`, `codecs`, `subclasses` to `FORBIDDEN_NAMES`; banned all `ast.Match*` nodes (closing `MatchClass.kwd_attrs`); validated `alias.asname`, `ast.arg.arg`, and `ast.keyword.arg`.
   - Pre-imported validated allowlist modules before arming permanent CPython C-level `sys.addaudithook` blocking `open`, `os.*`, `subprocess.*`, `ctypes.*`, `socket.*`, `winreg.*`, `compile`, dynamic `exec`, and non-allowlist `import` (`36/36` AST/sandbox attack vectors + `7/7` direct runtime audit-hook / restricted-import probes blocked).
2. **[HIGH] Zero false positives across all 391 manifest items** (`src/vision_sleuth/eval/loaders.py`, `scripts/run_eval.py`, `tests/test_eval.py`):
   - Tightened bare numeric distinctiveness check to `len(norm_answer) >= 5` so single-digit `CountBenchQA` answers (`1`–`5`) do not collide with prompt numbering/defaults, while preserving `cue_pat` checks.
   - Added `system_prompt` + `tool_descriptions` leakage assertions in `scripts/run_eval.py` (plus `tools_used` on resumed runs) and added a regression test spanning all `391` locked items × `3` agent modes.
3. **[LOW] C++20 `som_greedy_layout_impl` double-domain clamp** (`cpp/src/ops.cpp`, `tests/test_cpp_ops.py`):
   - Added `clamp_round_int()` clamping in `double` domain before `std::llrint()` so extreme finite coords (`1e30`, `-1e30`) match Python `np.array_equal`; rebuilt `_cpp_ops` (`0` warnings, `0` errors).
4. **[LOW] LF `newline="\n"` & doc sync** (`benchmarks/build_ablation_matrix.py`, `docs/ARCHITECTURE_AND_INTERVIEW.md`, `docs/DESIGN.md`, `docs/AUDIT_DOSSIER.md`):
   - Enforced `newline="\n"` on all 3 outputs in `build_ablation_matrix.py` and updated stale `15/15` references to `36/36` + `sys.addaudithook`.

---

## Release `v1.0.3` — Third-Round Audit Final Closure

1. **In-memory `<sandbox>` traceback formatting** (`src/vision_sleuth/sandbox/_worker.py`, `tests/test_sandbox.py`):
   - Replaced `traceback.TracebackException(...).format()` (which lazily invokes `linecache -> tokenize.open` and trips the armed `sys.addaudithook`) with pure in-memory `_format_sandbox_traceback()` walking `exc.__traceback__` and emitting only `<sandbox>` frames.
   - Added `test_sandbox_runtime_exception_returns_structured_error_under_audit_hook` verifying `1 / 0` returns structured `ZeroDivisionError` with `"line 1"` (not `WorkerCrash`).
2. **Audit dossier sync** (`docs/AUDIT_DOSSIER.md`): updated title, release tag metadata, tag chain (`v1.0.1`–`v1.0.3`), and `docs/assets/eval_trace_samples/` listing.

---

## Release `v1.0.4` — Fourth-Round Cross-Audit Final Closure

1. **Clean no-`torch` CPU test collection** (`tests/test_integration_e2e.py`, `tests/test_vision_experts_gpu.py`, `.github/workflows/ci.yml`): moved `torch` imports into `@pytest.mark.gpu` tests via `pytest.importorskip("torch")` and removed the CPU `torch` install workaround from GitHub Actions `cpu-audit` so `pip install -e ".[dev]"` + `pytest -m "not gpu"` passes natively.
2. **Server upload hardening** (`src/vision_sleuth/server/app.py`, `tests/test_server.py`): added `MAX_UPLOAD_PIXELS = 100_000_000` with `Image.DecompressionBombError` / `DecompressionBombWarning` handling returning HTTP `413`; enforced consistency among detected `img.format`, file extension, and `Content-Type` returning HTTP `400` on spoofing (e.g., PNG bytes uploaded as `.jpg`).
3. **Non-blocking sync SSE `live_runner`** (`src/vision_sleuth/server/app.py`, `tests/test_server.py`): offloaded sync runner execution and iteration onto `asyncio.to_thread(...)` so blocking sync generators never stall concurrent `/api/health` requests.
4. **Grayscale `letterbox_pad_image` tuple `pad_value`** (`src/vision_sleuth/tools/image_ops.py`, `tests/test_image_ops.py`): coerced tuple/list `pad_value` to scalar on 2D grayscale inputs and aligned channel count on 3D inputs.
5. **Windows UTF-8 CLI smoke & test stability** (`scripts/prepare_benchmarks.py`, `tests/test_eval.py`): replaced non-ASCII em-dash with `-`, safely reconfigured stdout/stderr to UTF-8, and passed `PYTHONUTF8=1` with `errors="replace"` in `test_prepare_benchmarks_dry_run_smoke`.
6. **Sandbox `numpy.random.default_rng` warmup** (`src/vision_sleuth/sandbox/_worker.py`, `tests/test_sandbox.py`): pre-warmed `np.random.default_rng` before arming the C-level audit hook so legitimate NumPy RNG calculations work under full runtime protection.
7. **Package & runtime version alignment** (`pyproject.toml`, `src/vision_sleuth/__init__.py`, `tests/test_smoke.py`, `tests/test_server.py`): bumped `0.1.0 -> 1.0.4` to match Git release tag `v1.0.4` and `/api/health`.
8. **Auditability wording alignment** (`README.md`, `docs/DESIGN.md`, `docs/ARCHITECTURE_AND_INTERVIEW.md`, `docs/AUDIT_DOSSIER.md`): explicitly clarified that all `2,346` per-item accuracy/latency/USD/error/`stop_reason`/`tools_used` records and McNemar p-values are recomputable from `benchmarks/eval_*.json`, while token averages are benchmark-level aggregates backed by `18` sanitized full Trace JSON samples in `docs/assets/eval_trace_samples/`.








