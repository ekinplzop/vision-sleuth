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

- **Gate 3**: Configure `.env` (`GEMINI_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`, or local `Qwen2.5-VL-7B` endpoint) and run 5 real high-res images end-to-end into `docs/assets/phase3_samples/`.
- **Gate 4**: Run `scripts/prepare_benchmarks.py` to lock full SHA256 manifests (`vstar_bench` 191, `countbench` 100, `hr_bench` 100), then execute Baseline-1 (`benchmarks/eval_baseline.json`).
- **Gate 5**: Execute all 4 ablation tiers + Tier 4 local `Qwen2.5-VL-7B` on RTX 5070 Ti, generate Pareto plots and bad-case taxonomy, iterate v1.0 -> v1.1.
- **Gate 6**: Capture 3 workbench screenshots + 1 demo GIF into `docs/assets/` using real live/replayed traces.



