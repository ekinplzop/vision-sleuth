"""Runtime configuration defaults for VisionSleuth."""

from __future__ import annotations

from pydantic import BaseModel, Field


class FoveatedConfig(BaseModel):
    """Foveated vision resolution limits."""

    overview_max_side: int = Field(default=768, gt=0)
    zoom_max_side: int = Field(default=1024, gt=0)


class VRAMBudgetConfig(BaseModel):
    """Local RTX 5070 Ti VRAM guardrails for visual experts."""

    target_gb: float = Field(default=3.5, gt=0.0)
    peak_limit_gb: float = Field(default=5.0, gt=0.0)


class SandboxConfig(BaseModel):
    """Safety limits for the AST-guarded Python/OpenCV verification sandbox."""

    timeout_s: float = Field(default=5.0, gt=0.0)
    max_memory_mb: int = Field(default=512, ge=128)
    max_code_bytes: int = Field(default=32768, gt=0)
    max_ast_nodes: int = Field(default=2000, gt=0)
    max_output_chars: int = Field(default=8192, gt=0)


class VisionSleuthConfig(BaseModel):
    """Top-level configuration object."""

    foveated: FoveatedConfig = Field(default_factory=FoveatedConfig)
    vram: VRAMBudgetConfig = Field(default_factory=VRAMBudgetConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
