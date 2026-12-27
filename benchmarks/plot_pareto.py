"""Render Pareto frontier charts (accuracy vs USD and accuracy vs latency)."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent

TIER_DISPLAY_LABELS: dict[str, str] = {
    "tier1_pure_768": "Tier 1a: Pure 768px",
    "tier1_pure_fullres": "Tier 1b: Pure Full-Res",
    "tier2_crop_only": "Tier 2: Crop-Only Agent",
    "tier3_full_hybrid": "Tier 3: Full Hybrid v1.0 (5070 Ti)",
    "tier3_full_hybrid_v1_1": "Tier 3: Full Hybrid v1.1 (5070 Ti)",
    "tier4_local_only": "Tier 4: Local-Only (5070 Ti)",
}

TIER_COLORS: dict[str, str] = {
    "tier1_pure_768": "#64748b",
    "tier1_pure_fullres": "#94a3b8",
    "tier2_crop_only": "#f59e0b",
    "tier3_full_hybrid": "#60a5fa",
    "tier3_full_hybrid_v1_1": "#2563eb",
    "tier4_local_only": "#10b981",
}


@dataclass(frozen=True)
class TierPoint:
    """Single plotted tier point."""

    tier: str
    label: str
    accuracy_pct: float
    avg_usd: float
    avg_latency_s: float
    color: str


def _load_tier_points(matrix_path: Path) -> tuple[list[TierPoint], str]:
    payload = json.loads(matrix_path.read_text(encoding="utf-8"))
    dataset = "Benchmark"
    entries: list[tuple[str, dict[str, Any]]] = []

    if isinstance(payload, dict):
        dataset = str(payload.get("dataset") or dataset)
        tiers_obj = payload.get("tiers")
        if isinstance(tiers_obj, dict):
            entries = [(str(k), v) for k, v in tiers_obj.items() if isinstance(v, dict)]
        elif isinstance(payload.get("comparison_table"), list):
            for row in payload["comparison_table"]:
                if isinstance(row, dict) and "tier" in row:
                    entries.append((str(row["tier"]), row))
    elif isinstance(payload, list):
        for row in payload:
            if isinstance(row, dict) and "tier" in row:
                entries.append((str(row["tier"]), row))

    if not entries:
        raise ValueError(f"No tier entries found in ablation matrix JSON: {matrix_path}")

    points: list[TierPoint] = []
    for tier_name, info in entries:
        acc_raw = float(info.get("accuracy", 0.0))
        acc_pct = acc_raw * 100.0 if acc_raw <= 1.0 else acc_raw
        avg_usd = float(info.get("avg_usd", 0.0))
        if "avg_latency_s" in info:
            avg_lat_s = float(info["avg_latency_s"])
        else:
            avg_lat_s = float(info.get("avg_latency_ms", 0.0)) / 1000.0
        points.append(
            TierPoint(
                tier=tier_name,
                label=TIER_DISPLAY_LABELS.get(tier_name, tier_name),
                accuracy_pct=acc_pct,
                avg_usd=avg_usd,
                avg_latency_s=avg_lat_s,
                color=TIER_COLORS.get(tier_name, "#6366f1"),
            )
        )
    return points, dataset


def compute_pareto_frontier(
    points: list[TierPoint],
    x_attr: str,
) -> list[TierPoint]:
    """Return non-dominated points maximizing accuracy_pct and minimizing x_attr."""
    # Sort by cost/latency ascending, then accuracy descending.
    ordered = sorted(points, key=lambda p: (float(getattr(p, x_attr)), -p.accuracy_pct))
    frontier: list[TierPoint] = []
    best_acc = float("-inf")
    for pt in ordered:
        if pt.accuracy_pct > best_acc + 1e-12:
            frontier.append(pt)
            best_acc = pt.accuracy_pct
    return frontier


def _render_single_chart(
    points: list[TierPoint],
    *,
    x_attr: str,
    x_label: str,
    title: str,
    output_path: Path,
    x_fmt: str,
) -> Path:
    frontier = compute_pareto_frontier(points, x_attr)
    frontier_names = {p.tier for p in frontier}

    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    # Plot Pareto frontier polyline first.
    if len(frontier) >= 2:
        fx = [float(getattr(p, x_attr)) for p in frontier]
        fy = [p.accuracy_pct for p in frontier]
        ax.plot(
            fx,
            fy,
            linestyle="--",
            linewidth=2.0,
            color="#0f172a",
            alpha=0.8,
            label="Pareto frontier",
            zorder=2,
        )

    # Scatter points.
    xs_all = [float(getattr(p, x_attr)) for p in points]
    ys_all = [p.accuracy_pct for p in points]
    x_span = max(xs_all) - min(xs_all) if len(xs_all) > 1 else max(abs(xs_all[0]), 1.0)
    y_span = max(ys_all) - min(ys_all) if len(ys_all) > 1 else 10.0
    if x_span <= 0:
        x_span = 1.0
    if y_span <= 0:
        y_span = 10.0

    is_vstar = "191 full" in title.lower()
    if x_attr == "avg_usd" and not is_vstar:
        _offset_map: dict[str, tuple[int, int]] = {
            "tier4_local_only": (14, -8),
            "tier1_pure_768": (-48, 28),
            "tier1_pure_fullres": (-92, -56),
            "tier2_crop_only": (-110, 32),
            "tier3_full_hybrid": (-55, 36),
            "tier3_full_hybrid_v1_1": (-10, -56),
        }
    elif x_attr == "avg_usd" and is_vstar:
        _offset_map = {
            "tier4_local_only": (14, -8),
            "tier1_pure_768": (-48, 28),
            "tier1_pure_fullres": (-115, -56),
            "tier2_crop_only": (-110, 28),
            "tier3_full_hybrid": (-60, 36),
            "tier3_full_hybrid_v1_1": (-10, -56),
        }
    elif not is_vstar:
        _offset_map = {
            "tier4_local_only": (14, -8),
            "tier1_pure_768": (-48, 28),
            "tier1_pure_fullres": (-92, -56),
            "tier2_crop_only": (-120, 32),
            "tier3_full_hybrid": (-12, 34),
            "tier3_full_hybrid_v1_1": (12, -56),
        }
    else:
        _offset_map = {
            "tier4_local_only": (14, -8),
            "tier1_pure_768": (-48, 28),
            "tier1_pure_fullres": (-100, -56),
            "tier2_crop_only": (12, 24),
            "tier3_full_hybrid": (-120, 36),
            "tier3_full_hybrid_v1_1": (12, -52),
        }
    ax.set_xlim(min(xs_all) - 0.14 * x_span, max(xs_all) + 0.36 * x_span)
    ax.set_ylim(max(0.0, min(ys_all) - 0.24 * y_span), min(112.0, max(ys_all) + 0.28 * y_span))

    for idx, pt in enumerate(points):
        xv = float(getattr(pt, x_attr))
        yv = pt.accuracy_pct
        is_frontier = pt.tier in frontier_names
        ax.scatter(
            xv,
            yv,
            s=170 if is_frontier else 115,
            color=pt.color,
            edgecolors="#0f172a" if is_frontier else "#ffffff",
            linewidths=2.0 if is_frontier else 1.2,
            marker="D" if is_frontier else "o",
            zorder=4 if is_frontier else 3,
            label=f"{pt.label}{' ★' if is_frontier else ''}",
        )
        default_off = (10, 12 if idx % 2 == 0 else -22)
        x_offset, y_offset = _offset_map.get(pt.tier, default_off)
        ax.annotate(
            f"{pt.label}\n({yv:.1f}%, {x_fmt.format(xv)})",
            xy=(xv, yv),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            fontsize=7.6,
            color="#0f172a",
            fontweight="bold" if is_frontier else "normal",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7},
            bbox={"boxstyle": "round,pad=0.24", "fc": "#ffffff", "ec": "#cbd5e1", "alpha": 0.94},
            zorder=5,
        )

    ax.set_xlabel(x_label, fontsize=10.5, fontweight="bold", color="#0f172a")
    ax.set_ylabel("Accuracy (%)", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a", pad=12)
    ax.grid(True, linestyle=":", color="#cbd5e1", linewidth=0.9, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return output_path


def plot_pareto_charts(
    input_path: str | Path,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Generate both Pareto PNG charts from an ablation matrix JSON file."""
    matrix_file = Path(input_path)
    out_dir = Path(output_dir)
    points, dataset = _load_tier_points(matrix_file)

    usd_path = _render_single_chart(
        points,
        x_attr="avg_usd",
        x_label="Average Cost per Question (USD)",
        title=f"VisionSleuth Pareto: Accuracy vs Cost\n{dataset}",
        output_path=out_dir / "pareto_accuracy_vs_usd.png",
        x_fmt="${:.4f}",
    )
    lat_path = _render_single_chart(
        points,
        x_attr="avg_latency_s",
        x_label="Average Latency per Question (s)",
        title=f"VisionSleuth Pareto: Accuracy vs Latency\n{dataset}",
        output_path=out_dir / "pareto_accuracy_vs_latency.png",
        x_fmt="{:.2f}s",
    )
    return usd_path, lat_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot VisionSleuth Pareto frontier charts from an ablation matrix JSON."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "eval_ablation_matrix.json",
        help="Path to ablation matrix JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "assets",
        help="Directory where Pareto PNG charts will be saved.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    usd_path, lat_path = plot_pareto_charts(args.input, args.output_dir)
    print(f"Saved: {usd_path}")
    print(f"Saved: {lat_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
