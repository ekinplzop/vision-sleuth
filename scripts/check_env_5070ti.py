"""Phase 0 hardware and Blackwell sm_120 environment verification script."""

from __future__ import annotations

import importlib
import importlib.util
import re
import sys
import time


def _parse_version_pair(raw: str) -> tuple[int, int]:
    match = re.match(r"^(\d+)\.(\d+)", raw.strip())
    if not match:
        return (0, 0)
    return (int(match.group(1)), int(match.group(2)))


def _get_pkg_version(module_name: str) -> str:
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001
        return f"NOT_INSTALLED ({type(exc).__name__}: {exc})"
    return str(getattr(mod, "__version__", "unknown"))


def main() -> int:
    failures: list[str] = []

    print("=== VisionSleuth RTX 5070 Ti (sm_120) Environment Check ===")
    print(f"python: {sys.version.split()[0]}")

    # Check forbidden package: PaddlePaddle conflicts with PyTorch/CUDA 12.8
    for forbidden in ("paddle", "paddlepaddle"):
        if importlib.util.find_spec(forbidden) is not None:
            msg = f"FORBIDDEN package detected: {forbidden}"
            print(f"[FAIL] {msg}")
            failures.append(msg)
    print("[PASS] paddle/paddlepaddle not installed")

    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] Failed to import torch: {exc}")
        return 1

    torch_ver = torch.__version__
    cuda_ver = torch.version.cuda
    print(f"torch: {torch_ver}")
    print(f"torch.version.cuda: {cuda_ver}")

    if _parse_version_pair(torch_ver) < (2, 7):
        failures.append(f"torch version >= 2.7 required, got {torch_ver}")

    if not cuda_ver or _parse_version_pair(cuda_ver) < (12, 8):
        failures.append(f"CUDA >= 12.8 required for Blackwell sm_120, got {cuda_ver}")

    if not torch.cuda.is_available():
        failures.append("torch.cuda.is_available() is False")
    else:
        device_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        total_vram_gb = props.total_memory / (1024**3)
        capability = torch.cuda.get_device_capability(0)
        print(f"gpu_name: {device_name}")
        print(f"vram_total_gb: {total_vram_gb:.2f}")
        print(f"device_capability: {capability}")

        if "RTX 5070 Ti" not in device_name:
            failures.append(f"Expected RTX 5070 Ti, got {device_name}")
        if capability != (12, 0):
            failures.append(f"Expected compute capability (12, 0), got {capability}")

        # bf16 matmul smoke test
        try:
            torch.cuda.reset_peak_memory_stats(0)
            a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            b = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            c = torch.matmul(a, b)
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            norm = float(c.float().norm().item())
            finite = bool(torch.isfinite(c).all().item())
            peak_mb = torch.cuda.max_memory_allocated(0) / (1024**2)
            print(
                f"bf16_matmul_smoke: finite={finite} norm={norm:.4f} "
                f"elapsed_ms={elapsed_ms:.3f} peak_vram_mb={peak_mb:.2f}"
            )
            if not finite or norm <= 0.0:
                failures.append(f"bf16 matmul sanity failed: finite={finite}, norm={norm}")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"bf16 matmul raised exception: {exc}")

    # Key companion libraries
    for mod_name in ("torchvision", "transformers", "onnxruntime", "cv2", "PIL", "numpy"):
        print(f"{mod_name}: {_get_pkg_version(mod_name)}")

    if failures:
        print("\n=== RESULT: FAIL ===")
        for item in failures:
            print(f"  - {item}")
        return 1

    print("\n=== RESULT: PASS ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
