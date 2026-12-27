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

