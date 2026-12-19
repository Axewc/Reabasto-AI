"""Forecast metrics for horizon totals: WAPE of the median, pinball loss, coverage."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import polars as pl

from reabasto.domain import quantile_column


def wape(y: np.ndarray, q50: np.ndarray) -> float:
    """sum|y - q50| / sum y. Weighted by volume, so it reads as a share of units missed."""
    total = float(np.sum(y))
    return float(np.sum(np.abs(y - q50)) / total) if total > 0 else float("nan")


def pinball(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    """Mean quantile loss: under-forecasts cost alpha per unit, over-forecasts 1 - alpha."""
    diff = y - q
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1) * diff)))


def coverage(y: np.ndarray, q: np.ndarray) -> float:
    """Share of cases with actual demand <= the quantile. Should be close to alpha."""
    return float(np.mean(y <= q))


def score(y: np.ndarray, preds: Mapping[float, np.ndarray]) -> dict[str, float]:
    """All metrics for one set of rows; `preds` maps alpha -> predicted quantile."""
    out = {"n": float(len(y))}
    if 0.5 in preds:
        out["wape_q50"] = wape(y, preds[0.5])
    for alpha, q in sorted(preds.items()):
        col = quantile_column(alpha)
        out[f"pinball_{col}"] = pinball(y, q, alpha)
        out[f"coverage_{col}"] = coverage(y, q)
    return out


def score_by_group(
    df: pl.DataFrame, target: str, pred_cols: Mapping[float, str], by: str = "family"
) -> pl.DataFrame:
    """One row per group plus an `ALL` row. `pred_cols` maps alpha -> column name."""

    def one(frame: pl.DataFrame, name: str) -> dict:
        y = frame[target].to_numpy()
        preds = {a: frame[c].to_numpy() for a, c in pred_cols.items()}
        return {by: name, **score(y, preds)}

    rows = [one(df, "ALL")]
    for (name,), frame in sorted(df.group_by(by), key=lambda kv: str(kv[0][0])):
        rows.append(one(frame, str(name)))
    return pl.DataFrame(rows)
