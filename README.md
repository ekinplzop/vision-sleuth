# VisionSleuth

Active visual reasoning and traceable forensic agent system for ultra-high-resolution images ("Thinking with Images").

## Status

Currently completing **Phase 0** (environment & repository initialization) and **Phase 1** (3x3 homogeneous affine coordinate provenance tree, image operations, and AST-guarded isolated Python/OpenCV sandbox).

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the full phase plan and acceptance gates, and [`docs/PROGRESS.md`](docs/PROGRESS.md) for recorded verification evidence.

## Quick Verification

```bash
python scripts/check_env_5070ti.py
python -m pytest -v
python scripts/audit.py
```
