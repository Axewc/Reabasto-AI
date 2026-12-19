"""Static frontier chart: average inventory (MXN) against fill rate, model vs baseline."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from reabasto.policy.metrics import TOTAL  # noqa: E402

MODEL_COLOR = "#257de0"
BASELINE_COLOR = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
TITLES = {TOTAL: "Total"}


def _mxn(value: float, _pos: int) -> str:
    if abs(value) >= 1e6:
        return f"${value / 1e6:,.1f}M"
    return f"${value / 1e3:,.0f}k"


def _panel(ax, frontier: pl.DataFrame, family: str, comparison: dict | None) -> None:
    fam = frontier.filter(pl.col("family") == family)
    curves = (
        ("baseline", BASELINE_COLOR, "Baseline MA28 × (H + k)"),
        ("model", MODEL_COLOR, "Modelo (cuantil)"),
    )
    for policy, color, name in curves:
        pts = fam.filter(pl.col("policy") == policy).sort("fill_rate")
        x, y = pts["fill_rate"].to_numpy(), pts["avg_inventory_mxn"].to_numpy()
        ax.plot(
            x,
            y,
            color=color,
            lw=2,
            marker="o",
            ms=5,
            label=name,
            zorder=3,
            markeredgecolor="white",
            markeredgewidth=1,
        )
        if policy == "model" and len(x):
            # Label only the ends so the dense quantile points stay readable.
            for lab, xi, yi in {(pts["label"][0], x[0], y[0]), (pts["label"][-1], x[-1], y[-1])}:
                ax.annotate(
                    lab,
                    (xi, yi),
                    xytext=(0, -14),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color=TEXT_2,
                )
    if comparison and comparison.get("in_range"):
        f = comparison["fill_rate"]
        m, b = comparison["model_inventory_mxn"], comparison["baseline_inventory_mxn"]
        ax.plot([f, f], [m, b], color=TEXT_2, lw=1, ls="--", zorder=2)
        ax.scatter([f], [b], s=60, facecolor="white", edgecolor=BASELINE_COLOR, lw=2, zorder=4)
        ax.scatter([f], [m], s=90, color=MODEL_COLOR, edgecolor="white", lw=1.5, zorder=5)
        ax.annotate(
            f"{comparison['change_pct']:+.1f}%".replace("-", "−"),
            (f, (m + b) / 2),
            xytext=(6, 0),
            textcoords="offset points",
            fontsize=9,
            color=TEXT,
            fontweight="bold",
            va="center",
        )
    ax.set_title(TITLES.get(family, family.title()), fontsize=11, color=TEXT, loc="left")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(FuncFormatter(_mxn))
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.set_xlabel("Fill rate (unidades vendidas / demanda)", fontsize=8, color=TEXT_2)


def plot_frontier(
    frontier: pl.DataFrame, comparisons: dict[str, dict], path: Path, point: str = "q90"
) -> Path:
    """One panel per family plus the total; the q90 comparison point is highlighted."""
    families = [TOTAL] + sorted(set(frontier["family"].to_list()) - {TOTAL})
    fig, axes = plt.subplots(1, len(families), figsize=(5 * len(families), 4.2), squeeze=False)
    for ax, fam in zip(axes[0], families, strict=True):
        _panel(ax, frontier, fam, comparisons.get(fam))
    axes[0][0].set_ylabel("Inventario promedio (MXN)", fontsize=8, color=TEXT_2)
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=TEXT)
    fig.suptitle(
        f"Inventario vs fill rate en 12 semanas simuladas · resaltado: modelo {point} "
        "y baseline interpolado al mismo fill rate",
        x=0.01,
        ha="left",
        fontsize=11,
        color=TEXT,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path
