"""Shared types for VisionSleuth."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


class Point2D(BaseModel):
    """A 2D pixel coordinate `(x, y)` in a specific transform node frame."""

    x: float
    y: float

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


class BBox(BaseModel):
    """Axis-aligned bounding box `(x0, y0, x1, y1)`."""

    x0: float
    y0: float
    x1: float
    y1: float
    label: str | None = None
    score: float | None = Field(default=None, ge=0.0, le=1.0)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    def clamped(self, image_width: int, image_height: int) -> BBox:
        x0 = min(max(self.x0, 0.0), float(image_width))
        y0 = min(max(self.y0, 0.0), float(image_height))
        x1 = min(max(self.x1, 0.0), float(image_width))
        y1 = min(max(self.y1, 0.0), float(image_height))
        return BBox(x0=x0, y0=y0, x1=x1, y1=y1, label=self.label, score=self.score)


@dataclass
class ImageOpResult:
    """Output of a provenance-tracked image operation."""

    image: np.ndarray
    node_id: str
    parent_node_id: str
    op: str
    width: int
    height: int
    params: dict[str, Any] = field(default_factory=dict)
