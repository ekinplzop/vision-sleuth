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
