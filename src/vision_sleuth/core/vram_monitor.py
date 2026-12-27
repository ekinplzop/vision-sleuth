"""GPU VRAM monitoring utilities with safe CPU-only fallbacks."""

from __future__ import annotations

import gc
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class VRAMSnapshot:
    """Point-in-time CUDA memory usage snapshot."""

    cuda_available: bool
    device: int
    device_name: str
    allocated_mb: float
    reserved_mb: float
    max_allocated_mb: float
    total_mb: float

    @property
    def allocated_gb(self) -> float:
        return self.allocated_mb / 1024.0

    @property
    def max_allocated_gb(self) -> float:
        return self.max_allocated_mb / 1024.0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["allocated_gb"] = round(self.allocated_gb, 4)
        data["max_allocated_gb"] = round(self.max_allocated_gb, 4)
        return data


def _try_torch() -> Any | None:
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    return torch


def get_vram_snapshot(device: int = 0) -> VRAMSnapshot:
    torch = _try_torch()
    if torch is None or not torch.cuda.is_available():
        return VRAMSnapshot(
            cuda_available=False,
            device=device,
            device_name="cpu",
            allocated_mb=0.0,
            reserved_mb=0.0,
            max_allocated_mb=0.0,
            total_mb=0.0,
        )
    mb = 1024.0 * 1024.0
    props = torch.cuda.get_device_properties(device)
    return VRAMSnapshot(
        cuda_available=True,
        device=device,
        device_name=str(torch.cuda.get_device_name(device)),
        allocated_mb=round(float(torch.cuda.memory_allocated(device)) / mb, 2),
        reserved_mb=round(float(torch.cuda.memory_reserved(device)) / mb, 2),
        max_allocated_mb=round(float(torch.cuda.max_memory_allocated(device)) / mb, 2),
        total_mb=round(float(props.total_memory) / mb, 2),
    )


def reset_peak_vram(device: int = 0) -> None:
    torch = _try_torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def clear_cuda_cache() -> None:
    gc.collect()
    torch = _try_torch()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
