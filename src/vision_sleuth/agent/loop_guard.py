"""Execution budget enforcement and ROI stagnation detection for VisionSleuth."""

from __future__ import annotations

import time
from collections.abc import Callable

from pydantic import BaseModel

from vision_sleuth.agent.trace import AgentBudget
from vision_sleuth.core.types import BBox


def bbox_iou(a: BBox, b: BBox) -> float:
    """Compute axis-aligned Intersection-over-Union between two bounding boxes."""
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


class GuardDecision(BaseModel):
    """Result emitted by `LoopGuard` checks."""

    allow_continue: bool = True
    stop_reason: str | None = None
    event: str | None = None
    warning: str | None = None


class LoopGuard:
    """Prevents runaway spending, infinite ROI loops, and repeated tool failures."""

    def __init__(
        self,
        budget: AgentBudget | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.budget = budget or AgentBudget()
        self._clock = clock or time.monotonic
        self.start_time = self._clock()
        self.consecutive_errors = 0
        self.seen_root_crops: list[BBox] = []

    @property
    def elapsed_s(self) -> float:
        return max(0.0, self._clock() - self.start_time)

    def check_budget(
        self,
        steps_taken: int,
        total_usd: float,
        elapsed_s: float | None = None,
    ) -> GuardDecision:
        """Check hard step, cost, and wall-clock budgets."""
        elapsed = self.elapsed_s if elapsed_s is None else float(elapsed_s)
        if steps_taken >= self.budget.max_steps:
            return GuardDecision(
                allow_continue=False,
                stop_reason="budget_max_steps",
                event="budget_cutoff",
                warning=f"Reached max_steps limit ({self.budget.max_steps}); concluding.",
            )
        if self.budget.max_usd > 0.0 and total_usd >= self.budget.max_usd:
            return GuardDecision(
                allow_continue=False,
                stop_reason="budget_max_usd",
                event="budget_cutoff",
                warning=f"Reached max_usd limit (${self.budget.max_usd:.4f}); concluding.",
            )
        if elapsed >= self.budget.max_wall_time_s:
            return GuardDecision(
                allow_continue=False,
                stop_reason="budget_max_wall_time",
                event="budget_cutoff",
                warning=f"Reached max_wall_time_s limit ({self.budget.max_wall_time_s:.1f}s); concluding.",
            )
        return GuardDecision(allow_continue=True)

    def record_crop(self, root_bbox: BBox) -> GuardDecision:
        """Detect repeated zooms into nearly identical root regions (`IoU > threshold`)."""
        max_iou = 0.0
        for prev in self.seen_root_crops:
            iou = bbox_iou(root_bbox, prev)
            if iou > max_iou:
                max_iou = iou
        self.seen_root_crops.append(root_bbox)

        if max_iou > self.budget.stagnation_iou_threshold:
            return GuardDecision(
                allow_continue=True,
                event="roi_stagnation",
                warning=(
                    f"Stagnation detected: this crop overlaps a previously inspected ROI "
                    f"(IoU={max_iou:.2f} > {self.budget.stagnation_iou_threshold:.2f}). "
                    "Pivot strategy now: inspect a different region/scale, apply "
                    "enhance_contrast or rotate_image, invoke an expert tool/sandbox, "
                    "or call submit_answer with your best verified conclusion."
                ),
            )
        return GuardDecision(allow_continue=True)

    def record_tool_outcome(self, ok: bool) -> GuardDecision:
        """Track consecutive tool failures and trip a graceful stop if excessive."""
        if ok:
            self.consecutive_errors = 0
            return GuardDecision(allow_continue=True)

        self.consecutive_errors += 1
        if self.consecutive_errors >= self.budget.max_consecutive_errors:
            return GuardDecision(
                allow_continue=False,
                stop_reason="consecutive_tool_errors",
                event="tool_failure_cutoff",
                warning=(
                    f"Stopped after {self.consecutive_errors} consecutive tool errors; "
                    "concluding from accumulated evidence."
                ),
            )
        return GuardDecision(
            allow_continue=True,
            event="tool_error",
            warning=(
                f"Tool call failed ({self.consecutive_errors}/"
                f"{self.budget.max_consecutive_errors}). Fix arguments or switch tools."
            ),
        )
