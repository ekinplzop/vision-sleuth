# VisionSleuth

> **Active visual reasoning and traceable forensic agent system for ultra-high-resolution images (*"Thinking with Images"*).**

VisionSleuth replaces blind single-pass high-res VLM forwarding with a **cloud-edge active investigation loop**: a cloud VLM plans from a cheap `768px` foveated overview, zooms into high-risk ROIs (`1024px`), calls local **RTX 5070 Ti (`sm_120`, `bf16`)** visual experts (`GroundingDINO` + `SAM 2.1` + `RapidOCR`), verifies hypotheses inside an **AST-guarded isolated Python/OpenCV sandbox**, and projects every box, polygon, and mask deterministically back onto the root image via a **3×3 homogeneous affine Coordinate Provenance Tree**. Hot CPU geometry and Set-of-Mark (SoM) layout operators are accelerated by **C++20 / `pybind11`** kernels (`7.15×–388.58×` exact-match speedups), and every investigation replays step-by-step at zero API cost in the **Visual Detective Workbench**.

---

## Visual Detective Workbench Demo

![Visual Detective Workbench Demo](docs/assets/workbench_demo.gif)

| Small-Text OCR Trace (`case_01`) | Counting + Python Sandbox (`case_02`) | 14-Step Spatial + DINO/SoM (`case_03`) |
| :---: | :---: | :---: |
| ![Times Square OCR Workbench](docs/assets/workbench_01_ocr.png) | ![Produce Counting Workbench](docs/assets/workbench_02_counting.png) | ![Manhattan Spatial Workbench](docs/assets/workbench_03_spatial.png) |

---

## Architecture

```mermaid
flowchart LR
    IMG["High-Res Image (2K-4K+)"] --> FOV["Foveated Overview (768px)"]
    FOV --> AGENT["VisionSleuthAgent State Machine"]
    CLOUD["Cloud VLM Planner (OpenAI / Gemini / Anthropic)"] <--> AGENT
    AGENT --> PROV["3x3 Affine Coordinate Provenance Tree"]
    AGENT --> OPS["Image Ops (crop, resize, rotate, CLAHE, grid, SoM)"]
    AGENT --> SANDBOX["Isolated Python/OpenCV Sandbox (AST + -I + JobObject/RLIMIT)"]
    AGENT --> POOL["RTX 5070 Ti ExpertPool (bf16, <=1.20 GB Peak VRAM)"]
    POOL --> GDINO["GroundingDINO Base"]
    POOL --> SAM2["SAM 2.1 Hiera Small"]
    POOL --> OCR["RapidOCR (CPU ONNXRuntime)"]
    POOL --> CACHE["L1 LRU + L2 Atomic SHA256 Cache (zlib_b64_u8)"]
    OPS --> CPP["C++20 / pybind11 _cpp_ops (NMS, Soft-NMS, CC, SoM)"]
    PROV --> TRACE["TraceRecord JSON + Grounded Citations"]
    TRACE --> WEB["FastAPI + SSE Visual Detective Workbench"]
```

State machine loop: **`OBSERVE -> HYPOTHESIZE -> ACT -> VERIFY -> CONCLUDE`**, guarded by `LoopGuard` (step/USD/wall-clock budgets, consecutive-error cutoff, ROI IoU stagnation threshold `0.85`, and malformed JSON tool-call auto-repair).

---

## 4-Tier Ablation Benchmark (`391` Locked Items × `6` Configs = `2,346` Runs, `0` Errors)

All configurations were evaluated on the **exact same SHA256-locked manifests** and scorer (`benchmarks/eval_ablation_matrix.json`):
- **Cloud Planner**: `gpt-6.3-astra` (OpenAI-compatible endpoint)
- **Local Edge Planner (`Tier 4`)**: `Qwen/Qwen2.5-VL-3B-Instruct` (`bf16`, RTX 5070 Ti, `$0.0000` API cost)
- **Manifests**: `vstar_bench` (`craigwu/vstar_bench`, `191` full), `countbench` (`vikhyatk/CountBenchQA`, `100` seed=42), `hr_bench` (`echo840/OCRBench`, `100` seed=42 fallback; see [Limitations](#honest-limitations--trade-offs))
- **Auditability Scope**: All `2,346` per-item accuracy, latency, USD, error, `stop_reason`, `tools_used`, and paired McNemar p-values are directly recomputable from `benchmarks/eval_*.json`. Full `traces/` are gitignored; token metrics (`avg_prompt_tokens`, `avg_image_tokens`, `avg_completion_tokens`) are reported as benchmark-level aggregates backed by `18` sanitized full Trace JSON samples in [`docs/assets/eval_trace_samples/`](docs/assets/eval_trace_samples/index.json).

| Configuration | V\* Bench (191) | V\* Img Tok | CountBenchQA (100) | OCRBench (100) | Micro (391) | Macro | Avg Latency | Total USD | Avg Citations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tier1_pure_768` | 79.58% (152/191) | 494.42 | 94.00% (94/100) | 94.00% (94/100) | 86.96% | 89.19% | 6.23 s | $1.1442 | 0.00 |
| `tier1_pure_fullres` | 91.10% (174/191) | 2659.92 | 95.00% (95/100) | 96.00% (96/100) | 93.35% | 94.03% | 10.56 s | $2.8623 | 0.00 |
| `tier2_crop_only` | 92.15% (176/191) | 1435.21 | 95.00% (95/100) | 96.00% (96/100) | **93.86%** | **94.38%** | 13.97 s | $3.3852 | 0.90 |
| **`tier3_full_hybrid` (v1.0)** | **`93.72%`** (179/191) | **1823.27** | 91.00% (91/100) | 95.00% (95/100) | 93.35% | 93.24% | 15.31 s | $5.4912 | 0.98 |
| **`tier3_full_hybrid_v1_1` (v1.1)** | 90.58% (173/191) | **1789.01** | **`94.00%`** (94/100) | 95.00% (95/100) | 92.58% | 93.19% | **12.79 s** | $4.9295 | **1.14** |
| `tier4_local_only` (3B, `$0`) | 34.56% (66/191) | 0.00 | 13.00% (13/100) | 32.00% (32/100) | 28.39% | 26.52% | 2.00 s | **$0.0000** | 0.32 |

### Key Takeaways

- **Ultra-high-res `V* Bench` (`Tier 3 v1.0`)**: **`+14.14 pp`** vs `768px` (`79.58% -> 93.72%`, paired McNemar **`p = 7.43e-6`**) and **`+2.62 pp`** vs native full-res (`91.10% -> 93.72%`, `p = 0.442`, `N=191`), while cutting **`V*` image tokens by `31.5%`** (`2659.92 -> 1823.27`), matching native full-res latency (`16.99 s` vs `17.22 s`), and emitting pixel-grounded citations.
- **Bad-Case Iteration (`v1.0 -> v1.1`)**: See [`docs/assets/bad_case_taxonomy.md`](docs/assets/bad_case_taxonomy.md) (plus 18 exported full Trace JSON samples in [`docs/assets/eval_trace_samples/`](docs/assets/eval_trace_samples/index.json)). Steering counting tasks to `detect_objects(..., overlay_som=True)` instead of blind OpenCV thresholding recovered **`CountBenchQA` `+3.00 pp`** (`91.00% -> 94.00%`, McNemar `p = 0.508`, `N=100`), cut overall latency (`15.31 s -> 12.79 s`), and lowered total USD by **`-10.2%`** (`$5.4912 -> $4.9295`). The blanket anti-early-stop rule over-cropped already-clear `V*` items (`93.72% -> 90.58%`, `-3.14 pp`, `p = 0.307`), documenting a clear production policy takeaway.
- **Dataset Resolution Context**: Only `V* Bench` is truly ultra-high-resolution (`191/191 >= 1024px`, mean `2246×1583`, median long side `2250px`); `CountBenchQA` (`12/100 >= 1024px`, mean `538×427`) and `OCRBench` (`1/100 >= 1024px`, mean `198×66`) are mostly compact images, explaining why `crop_only` / `full` gains concentrate on `V* Bench`.
- **Offline Edge Reality (`Tier 4`)**: `Qwen2.5-VL-3B-Instruct` ran zero-OOM at **`$0.0000`** (`0.71 s/q` on `V*`), but struggled with reliable multi-turn JSON tool calling (`28.39%` micro accuracy) — quantifying the **`+65 pp`** gap between a tiny 3B offline planner and the cloud-edge hybrid (`Tier 3`).

### Pareto Frontiers

| V\* Bench: Accuracy vs USD | V\* Bench: Accuracy vs Latency |
| :---: | :---: |
| ![V* Pareto Accuracy vs USD](docs/assets/vstar_pareto/pareto_accuracy_vs_usd.png) | ![V* Pareto Accuracy vs Latency](docs/assets/vstar_pareto/pareto_accuracy_vs_latency.png) |

| Full 391-Item Suite: Accuracy vs USD | Full 391-Item Suite: Accuracy vs Latency |
| :---: | :---: |
| ![Full Pareto Accuracy vs USD](docs/assets/pareto_accuracy_vs_usd.png) | ![Full Pareto Accuracy vs Latency](docs/assets/pareto_accuracy_vs_latency.png) |

---

## RTX 5070 Ti Visual Expert & Cache Benchmarks

Measured on **`NVIDIA GeForce RTX 5070 Ti` (`16302.56 MB`, `bfloat16`)** via `benchmarks/vision_tools_5070ti.json`:

- **VRAM Budget**: all 3 models simultaneously resident **`603.75 MB`**, peak **`1225.94 MB` (`1.1972 GB`)** (well below `3.5 GB` target), post-unload **`73.12 MB`**.
- **Cache Integrity**: L1 LRU hit rate **`100%`**, L2 atomic disk hit rate **`100%`**, **`byte_equal_l1 = True`**, **`byte_equal_l2 = True`** (masks encoded with lossless `zlib_b64_u8`).

| Expert Tool | Device | Cold Load + Warmup | Uncached P50 / P95 | L1 Cache P50 (Speedup) | L2 Cache P50 (Speedup) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `GroundingDINO-base` | RTX 5070 Ti (`bf16`) | 3585.01 ms | 119.93 / 150.96 ms | 1.20 ms (**100.36×**) | 4.22 ms (**28.45×**) |
| `SAM 2.1 hiera-small` | RTX 5070 Ti (`bf16`) | 250.13 ms | 57.88 / 62.29 ms | 1.19 ms (**48.68×**) | 4.67 ms (**12.40×**) |
| `RapidOCR` (ONNXRuntime) | CPU (`0.0 MB` VRAM) | 394.96 ms | 193.86 / 247.05 ms | 1.14 ms (**169.61×**) | 5.37 ms (**36.07×**) |

---

## C++20 / `pybind11` Acceleration Kernels

Built with MSVC 14.44 (`/std:c++20 /O2 /fp:precise /W4`) and verified against the pure Python/NumPy reference (`benchmarks/cpp_ops_bench.json`):

| Operator | Python P50 (ms) | C++20 P50 (ms) | Speedup (P50) | Exact Match |
| :--- | ---: | ---: | ---: | :---: |
| `nms_2000` (`N=2000`, kept `1450`) | 1106.22 | **2.85** | **388.58×** | `True` |
| `nms_5000` (`N=5000`, kept `2879`) | 4955.05 | **13.03** | **380.37×** | `True` |
| `soft_nms_gaussian_1000` (`N=1000`, kept `952`) | 486.14 | **3.08** | **157.85×** | `True` (`diff=0.0`) |
| `soft_nms_linear_1000` (`N=1000`, kept `948`) | 440.25 | **1.62** | **272.60×** | `True` (`diff=0.0`) |
| `mask_cc_1024x1024` (`8`-conn, `min_area=64`)\* | 19.89 | **2.78** | **7.15×** | `True` |
| `som_layout_200` (`N=200` clustered) | 105.60 | **0.50** | **212.51×** | `True` |
| `som_layout_500` (`N=500` clustered) | 736.90 | **3.44** | **214.46×** | `True` |

*\*The `mask_cc_1024x1024` Python reference already uses C++-backed `cv2.connectedComponentsWithStats` + vectorized NumPy perimeter; the fused Union-Find + geometry pass still delivers `7.15×`.*

> **Amdahl's-law honesty**: Single-operator speedups (`7.15×–388.58×`) target CPU geometry/layout tail latency. Relative to GPU expert inference (`57.88–119.93 ms`) and multi-turn cloud-VLM calls (`12.79–15.31 s`), their share of end-to-end latency is small.

---

## Quickstart & Reproducibility

```bash
# 1. Install PyTorch cu128 for RTX 5070 Ti (Blackwell sm_120) first, then package
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
pip install -e ".[all,dev,cpp]"

# 2. Verify RTX 5070 Ti Blackwell sm_120 environment (PyTorch cu128 + bf16)
python scripts/check_env_5070ti.py

# 3. Download local visual experts (ModelScope, Xet-free parallel HTTP-Range)
python scripts/download_models.py

# 4. (Optional) Build C++20 / pybind11 acceleration kernels
python scripts/build_cpp.py

# 5. Run a single active investigation via CLI (requires API key in .env)
vision-sleuth run \
  --image path/to/highres.jpg \
  --query "Zoom into the distant blue billboard and read the URL." \
  --provider openai \
  --mode full \
  --trace-out traces/sample.json \
  --evidence-out traces/sample_evidence.png

# 6. Launch Visual Detective Workbench (zero-cost offline Replay works without API key)
uvicorn vision_sleuth.server.app:app --host 127.0.0.1 --port 8000

# 7. Run reproducible benchmark evaluation & test/audit gates
python scripts/run_eval.py --config tier3_full_hybrid
python -m pytest -v
python scripts/audit.py
```

For CPU-only environments (CI), run:

```bash
python -m ruff check src tests scripts benchmarks
python -m pytest -m "not gpu" -v
python scripts/audit.py --cpu-only
```

---

## Documentation Index

- [`docs/DESIGN.md`](docs/DESIGN.md) — System design whitepaper (foveated policy, 3×3 affine coordinate provenance math, VRAM budget, sandbox security, `LoopGuard`, C++20 kernels, anti-leakage eval).
- [`docs/ARCHITECTURE_AND_INTERVIEW.md`](docs/ARCHITECTURE_AND_INTERVIEW.md) — 3 paste-ready resume project descriptions + 20 deep-dive technical interview Q&As with real debugging stories.
- [`docs/assets/bad_case_taxonomy.md`](docs/assets/bad_case_taxonomy.md) — Full `Tier 3 v1.0` failure classification (`26 / 391`) and `v1.0 -> v1.1` iteration report.
- [`docs/PROGRESS.md`](docs/PROGRESS.md) — Phase-by-phase Gate verification logs (`phase-0` through `phase-8`).
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — Original roadmap, engineering constraints, and anti-cheating red lines.

---

## Honest Limitations & Trade-offs

1. **`v1.0 -> v1.1` prompt trade-off**: Enforcing a blanket crop rule before answering improved `CountBenchQA` (`91.00% -> 94.00%`) and cut total USD (`-10.2%`) and latency (`15.31 s -> 12.79 s`), but over-cropped clear `V* Bench` queries (`93.72% -> 90.58%`). Production deployments should keep the SoM counting rule while relaxing mandatory crops on high-confidence overview queries.
2. **Small local edge planner (`Tier 4`)**: `Qwen2.5-VL-3B-Instruct` proves offline zero-cost execution is feasible on an RTX 5070 Ti, but a 3B model yields only `28.39%` micro accuracy due to fragile multi-turn JSON tool calling. A 7B–8B quantized planner (`AWQ`/`EXL2`) or tool-call fine-tuning is needed for strong offline accuracy.
3. **`OCRBench` fallback for `HR-Bench`**: Because `DreamMr/HR-Bench` dataset viewer endpoints returned `404`/`401`/empty rows during Phase 4 setup, the `hr_bench` manifest transparently locks `100` deterministic (`seed=42`) items from `echo840/OCRBench` (`sha256=21db3f65...`).
4. **Single-operator vs end-to-end latency**: In cloud-edge mode, cloud VLM network/inference latency dominates (`~12.8–15.3 s/query`); the C++20 kernels prevent worst-case CPU tail stalls rather than cutting total API turnaround time by 100×.
