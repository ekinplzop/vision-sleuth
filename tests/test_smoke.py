"""Smoke tests for VisionSleuth package and configuration."""

from vision_sleuth import __version__
from vision_sleuth.core.config import VisionSleuthConfig
from vision_sleuth.core.types import BBox


def test_package_version_and_defaults() -> None:
    assert __version__ == "0.1.0"
    cfg = VisionSleuthConfig()
    assert cfg.foveated.overview_max_side == 768
    assert cfg.foveated.zoom_max_side == 1024
    assert cfg.vram.target_gb == 3.5
    assert cfg.vram.peak_limit_gb == 5.0
    assert cfg.sandbox.timeout_s == 5.0


def test_bbox_helpers() -> None:
    box = BBox(x0=-5.0, y0=10.0, x1=150.0, y1=80.0, label="sign", score=0.9)
    clamped = box.clamped(100, 100)
    assert clamped.as_tuple() == (0.0, 10.0, 100.0, 80.0)
    assert clamped.width == 100.0
    assert clamped.height == 70.0
    assert clamped.area == 7000.0
