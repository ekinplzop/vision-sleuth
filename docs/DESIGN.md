# VisionSleuth System Design Whitepaper

This document describes the architecture, mathematical derivations, security boundaries, and verified engineering trade-offs behind **VisionSleuth v1.0.4**. All numeric metrics correspond verbatim to committed artifacts under `benchmarks/*.json` and `docs/PROGRESS.md`. Note on committed audit granularity: `benchmarks/eval_*.json` commits per-item accuracy, latency, USD, errors, `stop_reason`, and `tools_used` across all `2,346` runs, while token metrics are reported as benchmark-level aggregates backed by `18` sanitized full Trace JSON samples under `docs/assets/eval_trace_samples/`.

---

## 1. Foveated Vision Policy & Token Economics

Sending raw 2K–4K+ images to a cloud VLM on every turn creates quadratic or tiled vision-token inflation: on the full `191`-item `V* Bench` (average `2246×1583`), native full-resolution single-pass inference (`tier1_pure_fullres`) consumes **`2659.92` image tokens/query** (`$2.4713` total, `17.22 s` avg latency).

VisionSleuth applies a **foveated (overview-first, crop-on-demand) policy**:
1. **Peripheral overview (`overview_1`)**: downsample the root image so its long side is capped at `overview_max_side = 768` (`494.42` image tokens/query on `V* Bench`, `5.38×` fewer image tokens than native full-res).
2. **Foveal zoom (`crop_and_zoom`)**: when the planner detects small text, distant objects, occlusion, or dense clusters, it requests a normalized or pixel ROI crop capped at `zoom_max_side = 1024`.
3. **Resulting token economics (`benchmarks/eval_ablation_matrix.json`)**:
   - `tier2_crop_only` cuts `V*` image tokens to **`1435.21` (`-46.0%` vs native full-res)** while raising accuracy from **`91.10% -> 92.15%`**.
   - `tier3_full_hybrid` (v1.0) uses **`1823.27` image tokens (`-31.5%` vs native full-res)** while raising `V*` accuracy to **`93.72%`** (`+14.14 pp` vs `768px`, `+2.62 pp` vs native full-res) at virtually identical latency (`16.99 s` vs `17.22 s`).

---

## 2. 3×3 Homogeneous Affine Coordinate Provenance Tree

Every image transformation (`crop`, `resize`, `rotate`, `letterbox_pad`) registers a node in `CoordinateProvenanceTree` (`src/vision_sleuth/core/provenance.py`) storing its `3×3 float64` homogeneous matrix $M_{\text{child} \leftarrow \text{parent}}$.

### 2.1 Transform Matrices (Pixel-Center Convention)

Pixel $(x, y)$ denotes the **center** of pixel index $(x, y)$, matching OpenCV's `cv2.warpAffine` / `cv2.resize` geometry convention.

1. **Crop** (`x0, y0` top-left origin in parent frame):

$$
M_{\text{crop}} = \begin{bmatrix} 1 & 0 & -x_0 \\ 0 & 1 & -y_0 \\ 0 & 0 & 1 \end{bmatrix}
$$

2. **Pixel-Center Resize** (`src_w × src_h -> dst_w × dst_h`, $s_x = W_{\text{dst}} / W_{\text{src}}$, $s_y = H_{\text{dst}} / H_{\text{src}}$):

   Mapping the continuous image domain $[-0.5, W_{\text{src}} - 0.5]$ onto $[-0.5, W_{\text{dst}} - 0.5]$ gives:

$$
x_{\text{dst}} + 0.5 = s_x (x_{\text{src}} + 0.5) \implies x_{\text{dst}} = s_x x_{\text{src}} + \tfrac{1}{2}(s_x - 1)
$$

$$
M_{\text{resize}} = \begin{bmatrix} s_x & 0 & \frac{1}{2}(s_x - 1) \\ 0 & s_y & \frac{1}{2}(s_y - 1) \\ 0 & 0 & 1 \end{bmatrix}
$$

   Naive scaling ($x_{\text{dst}} = s_x x_{\text{src}}$, omitting $\frac{1}{2}(s_x - 1)$) introduces systematic half-pixel drift across chained downscale/upscale operations.

3. **Rotation** (clockwise in $y$-down image coordinates):
   - **Exact right angles** ($90^\circ, 180^\circ, 270^\circ$ with `expand=True`) use exact integer permutations (`0`, `±1`, `W-1`, `H-1`) with zero trig rounding:

$$
M_{90^\circ} = \begin{bmatrix} 0 & -1 & H-1 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}, \quad
M_{180^\circ} = \begin{bmatrix} -1 & 0 & W-1 \\ 0 & -1 & H-1 \\ 0 & 0 & 1 \end{bmatrix}, \quad
M_{270^\circ} = \begin{bmatrix} 0 & 1 & 0 \\ -1 & 0 & W-1 \\ 0 & 0 & 1 \end{bmatrix}
$$

   - **Arbitrary angle $\theta$** rotates around parent center $(c_x, c_y) = ((W-1)/2, (H-1)/2)$ to destination center $(n_{cx}, n_{cy})$:

$$
M_{\text{rot}}(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta & n_{cx} - (c_x \cos\theta - c_y \sin\theta) \\ \sin\theta & \cos\theta & n_{cy} - (c_x \sin\theta + c_y \cos\theta) \\ 0 & 0 & 1 \end{bmatrix}
$$

4. **Letterbox Pad** (isotropic scale $s = \min(W_t / W_s, H_t / H_s)$ with centered integer offsets $p_l, p_t$):

$$
M_{\text{letterbox}} = M_{\text{pad}}(p_l, p_t) \cdot M_{\text{resize}}(W_s, H_s, W_{\text{scaled}}, H_{\text{scaled}})
$$

### 2.2 Chained Composition, Inverse & Mask Projection

For a node path $0 \to 1 \to \dots \to n$ from root to an arbitrary cropped/rotated view:

$$
M_{n \leftarrow 0} = M_{n \leftarrow n-1} \cdots M_{2 \leftarrow 1} M_{1 \leftarrow 0}, \qquad M_{0 \leftarrow n} = M_{n \leftarrow 0}^{-1}
$$

- **Points & Polygons**: multiply homogeneous coordinates $[x, y, 1]^\top$ by $M_{0 \leftarrow n}$.
- **Bounding Boxes**: transform all **4 corners** of `[x0, y0, x1, y1]` (handling arbitrary rotations cleanly) and take the axis-aligned envelope `[min x, min y, max x, max y]`.
- **Binary Masks**: warp back to root dimensions `(H_root, W_root)` via `cv2.warpAffine` using `M_{0 <- n}[:2, :]` with `cv2.INTER_LINEAR` interpolation and `>= 0.5` thresholding (`project_mask`).
- **Serialization**: the entire tree serializes cleanly into `TraceRecord.provenance_tree` for deterministic replay and offline Workbench rendering.

### 2.3 Gate 1 Verified Accuracy

- `60` random `3–5` layer nested transforms (`crop`, `resize`, `rotate`, `letterbox_pad`):
  - **Algebraic round-trip error**: `max_alg_err = 2.050e-13 px` (near IEEE 754 `float64` machine epsilon).
  - **Pixel round-trip error**: `max_pixel_err = 0.2008 px` (target `<= 1.0 px`).
- **Binary mask round-trip**: `IoU = 0.9960`, `centroid_err = 0.0211 px`.

---

## 3. Cloud-Edge Hybrid Architecture & RTX 5070 Ti (`sm_120`) VRAM Budget

### 3.1 Blackwell `sm_120` Engineering Choices

- **PyTorch `2.11.0+cu128` + `transformers 5.27.1` in native `bfloat16`** on Windows 11/10 (`sm_120`, `(12, 0)`).
- **Avoided legacy C++ CUDA extensions**: did *not* compile old `groundingdino` `ms_deform_attn` CUDA ops; used native `transformers` `GroundingDinoForObjectDetection` and `Sam2Model` implementations.
- **Avoided PaddlePaddle**: used CPU **`rapidocr-onnxruntime 1.4.4`** (`0.0 MB` VRAM) for OCR.
- **`transformers 5.x` API adaptations**: `post_process_grounded_object_detection` uses `threshold` (not `box_threshold`) and `"text_labels"`; `Sam2Processor` receives `pred_masks.float().cpu()` prior to `post_process_masks`.
- **Xet-free model downloads**: `hf-xet` stalled at `0 MB` on this host, so `scripts/download_models.py` uses **ModelScope CDN** with 8-worker parallel HTTP-Range (`206`) downloads and SHA256 verification.

### 3.2 Lazy `ExpertPool` & VRAM Lifecycle (`benchmarks/vision_tools_5070ti.json`)

- Baseline VRAM before loading experts: **`0.0 MB`**.
- `GroundingDINO-base` loaded (`bf16`): **`463.72 MB`** (`+463.72 MB`).
- `SAM 2.1 hiera-small` loaded (`bf16`): **`603.75 MB`** (`+140.03 MB`).
- `RapidOCR` loaded (CPU ONNXRuntime): **`603.75 MB`** (`+0.0 MB`).
- **Peak allocated VRAM** across all 3 experts running on 2048px images: **`1225.94 MB` (`1.1972 GB`)** vs `<= 3.5 GB` budget.
- **Post-unload VRAM**: **`73.12 MB`** (CUDA allocator retained context).

### 3.3 Two-Tier Deterministic SHA256 Cache

`src/vision_sleuth/tools/cache.py` keys every expert invocation on `(image_sha256, tool_name, model_version, canonical_params_json)`:
- **L1 cache**: in-process LRU dictionary (`1.14–1.20 ms` P50, **`48.68×–169.61×`** speedup vs uncached).
- **L2 cache**: atomic disk JSON write (temp file + `os.replace`) with lossless `zlib_b64_u8` binary mask encoding (`4.22–5.37 ms` P50, **`12.40×–36.07×`** speedup vs uncached).
- **Cold-pool bug caught & fixed**: `RapidOCRTool` originally mutated `model_version` inside `.load()`, causing cold-pool L2 cache misses. Resolving the version eagerly via `importlib.metadata.version("rapidocr-onnxruntime")` achieved **`100%` L1/L2 hit rate** with `byte_equal_l1 = True` and `byte_equal_l2 = True`.

---

## 4. Defense-in-Depth Python/OpenCV Sandbox

`src/vision_sleuth/sandbox/` protects the host from malicious or runaway agent-generated code via 3 independent layers:

1. **Layer 1 — Static AST Allowlist (`ast_guard.py`)**:
   - Hard caps: `max_bytes = 32768`, `max_nodes = 2000`.
   - Strict `ALLOWED_IMPORTS`: `math`, `statistics`, `collections`, `itertools`, `functools`, `json`, `re`, `fractions`, `decimal`, `numpy`, `cv2`, `PIL` (`Image`, `ImageDraw`, `ImageStat`, `ImageFilter`).
   - Blocks `FORBIDDEN_NAMES` (`open`, `eval`, `exec`, `compile`, `getattr`, `globals`, `os`, `sys`, `subprocess`, `socket`, `urllib`, `pathlib`, `ctypes`, `pickle`, `threading`, `asyncio`, `mro`, `bltns`, `enum`, `codecs`, `subclasses`, etc.) on **identifiers, `ast.Attribute`, `ast.ImportFrom`, `alias.asname`, `ast.arg.arg`, and `ast.keyword.arg`**, plus `FORBIDDEN_ATTR_CALLS` (`imread`, `imwrite`, `fromregex`, `save`, `savez`, `savez_compressed`, `load`, `memmap`, `FileStorage`, `VideoCapture`, `VideoWriter`, `haveImageReader`, `startfile`, `FileIO`, `format`, `format_map`, `spawn*`, `exec*`, `popen*`, `unlink`, `mkdir`, etc.).
   - Blocks `async def`, all `ast.Match*` (`match/case`) syntax (closing `MatchClass.kwd_attrs` string-attribute bypasses), and dunder attribute escape chains (`().__class__.__base__.__subclasses__()`).
2. **Layer 2 — Isolated Subprocess & CPython Runtime Audit Hook (`_worker.py`, `runner.py`)**:
   - Executes with `python -I` (isolated mode: ignores user site-packages, `PYTHONPATH`, and current working directory).
   - Passes image bytes **in-memory as base64 over stdin JSON** (`cv2.imdecode`) alongside detection/mask context — never passing host filesystem paths to the worker.
   - Pre-imports validated allowlist modules and then arms a permanent C-level **`sys.addaudithook`** immediately prior to `exec()`, hard-blocking `open`, `os.*`, `subprocess.*`, `ctypes.*`, `socket.*`, `winreg.*`, `compile`, dynamic `exec`, and any non-allowlist `import`.
3. **Layer 3 — OS Resource & Timeout Enforcement**:
   - **`512 MB` memory cap** enforced via **Windows Job Object** (`JOB_OBJECT_LIMIT_PROCESS_MEMORY`, strictly checking `OpenProcess` and `AssignProcessToJobObject` return values with `use_last_error=True`) on Windows and `resource.RLIMIT_AS` on POSIX.
   - **Hard wall-clock timeout kill** terminating the entire process tree.
   - **Gate 1 + `v1.0.2` verified**: `36/36` security attacks blocked + runtime `sys.addaudithook` C-level escape probe `7/7` blocked, infinite loop killed in **`1012.2 ms`**, `2/2` memory bombs (`1 GB bytearray`, `25000×25000 float64`) cleanly caught as `MemoryError`.

---

## 5. Active Investigation State Machine & `LoopGuard`

`src/vision_sleuth/agent/` executes a bounded finite-state loop:

```text
OBSERVE -> HYPOTHESIZE -> ACT -> VERIFY -> CONCLUDE
```

- **Tool gating by ablation mode**:
  - `pure`: no visual tools (single-pass baseline).
  - `crop_only`: `crop_and_zoom`, `rotate_image`, `enhance_contrast`, `draw_coord_grid`, `submit_answer`.
  - `full`: adds `detect_objects` (GroundingDINO + optional SoM), `segment_region` (SAM 2.1), `read_text` (RapidOCR), and `run_python_sandbox`.
- **`LoopGuard` safeguards**:
  - `max_steps`, `max_usd`, `max_wall_time_s`, and `max_consecutive_errors` hard cutoffs.
  - **ROI IoU stagnation detector**: warns/redirects the planner when repeated crop ROIs overlap an earlier crop with `IoU >= 0.85`.
  - **Malformed JSON auto-repair**: repairs minor JSON formatting errors with bounded `max_json_retries`.
- **`v1.0 -> v1.1` error-driven iteration**: auditing `26 / 391` v1.0 failures (`docs/assets/bad_case_taxonomy.md`) revealed `early_stop` (`38.5%`) and blind OpenCV thresholding inside `run_python_sandbox` (`15.4%` counting errors + `3.8%` sandbox error). Steering counting to `detect_objects(..., overlay_som=True)` lifted `CountBenchQA` **`+3.00 pp`** (`91.00% -> 94.00%`), cut overall latency (`15.31 s -> 12.79 s`), and lowered USD (`$5.4912 -> $4.9295`, `-10.2%`), while exposing that blanket anti-early-stop over-cropped already-clear `V*` queries (`93.72% -> 90.58%`).

---

## 6. C++20 / `pybind11` Acceleration Layer

`cpp/` builds `_cpp_ops` (`MSVC 19.44.35215.0 /std:c++20 /O2 /fp:precise /W4 /EHsc` via `CMake` + `Ninja`) with automatic fallback to `src/vision_sleuth/ops/reference.py` (`HAS_CPP_OPS`, `backend="auto"|"cpp"|"python"`).

| Kernel | Algorithm | Exactness Guarantee |
| :--- | :--- | :--- |
| `nms` | Stable descending sort + greedy IoU suppression | `np.array_equal` on indices (`388.58×` at `N=2000`, `380.37×` at `N=5000`) |
| `soft_nms` | Iterative argmax extraction; Gaussian `exp(-iou^2/sigma)` or Linear `(1-iou)` decay | `np.array_equal` indices, `max_score_diff = 0.0` (`157.85×` / `272.60×` at `N=1000`) |
| `mask_connected_components` | Two-pass Union-Find (path compression + rank) + fused area/centroid/bbox/4-neighbor exposed perimeter | `np.array_equal` mask, exact int `area`/`bbox`/`perimeter`, centroid `<= 1e-12` (`7.15×` vs `cv2` + NumPy at `1024×1024`) |
| `som_greedy_layout` | IEEE 754 `std::llrint` (round-half-to-even matching Python `round()`), 21 anchor/staggered candidates, cost `100*overlap + 0.05*dist` | `np.array_equal` tag rectangles (`212.51×` at `N=200`, `214.46×` at `N=500`) |

---

## 7. Reproducible Anti-Leakage Evaluation & Visual Detective Workbench

### 7.1 Benchmark Integrity & Statistical Significance

Every evaluation reads from SHA256-locked LF manifests (enforced via `.gitattributes`) checked automatically by `scripts/audit.py`:
- `benchmarks/manifests/vstar_bench.jsonl` (`191` items, mean `2246×1583`, median long side `2250px`, `191/191 >= 1024px`, `sha256=c72755f9c917a61acbfaf3cbf867178daf9e4bbd27e241c39c9bd5b0ccfeeddd`)
- `benchmarks/manifests/countbench.jsonl` (`100` items, mean `538×427`, median long side `450px`, `12/100 >= 1024px`, `sha256=b12cb24e7806c3bc0c835a3b504dde669c91590b08abf0152aaaea4b23d46069`)
- `benchmarks/manifests/hr_bench.jsonl` (`100` items, mean `198×66`, median long side `130px`, `1/100 >= 1024px`, `sha256=21db3f6565d622f4b6f3df5f4ab6db3a5b362a96a0274fd2d81f4989792a79c5`)

Exact two-sided paired **McNemar tests**:
- `V* Bench`: `tier3_full_hybrid` v1.0 vs `tier1_pure_768` → discordant `32` vs `5`, **`p = 7.43e-6`** (statistically significant); vs `tier1_pure_fullres` → `16` vs `11`, `p = 0.442`; vs `tier2_crop_only` → `13` vs `10`, `p = 0.678`; vs `tier3_full_hybrid_v1_1` → `15` vs `9`, `p = 0.307`.
- `CountBenchQA`: `tier3_full_hybrid_v1_1` vs `tier3_full_hybrid` v1.0 → discordant `6` vs `3`, `p = 0.508`.

`scripts/audit.py` enforces `0` leakage tokens (`ground_truth`, `gt_answer`, `gold_answer`, `correct_option`, `expected_answer`) across `src/vision_sleuth/agent/`, `src/vision_sleuth/tools/`, and `scripts/run_eval.py`; `0` local absolute paths in docs; valid JSON schemas across `benchmarks/*.json`; and clean git state.

### 7.2 FastAPI + SSE Workbench (`src/vision_sleuth/server/`, `web/`)

- **Zero-API-cost offline replay**: `replay.py` normalizes both legacy and Phase 3 `TraceRecord` schemas (`root_bbox`, `root_polygon`, `kind`, `#N <label>` SoM extraction, `tool_executions`, `image_tokens`, `total_estimated_usd`) and resolves `image_name` to `/api/uploads/<image_name>` strictly within `uploads_dir`.
- **Path-traversal security**: `validate_safe_id()` and `resolve_safe_child()` reject `/`, `\`, `..`, null bytes, and directory escapes (`400 Bad Request`).
- **Interactive bidirectional Canvas**: clicking any DINO box, Zoom ROI, or SoM badge highlights the citing timeline step and vice versa; verified in headless Edge (`1600×960`) with `0` console errors, `0` JS exceptions, and `0` network errors.
