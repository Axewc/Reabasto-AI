"""Baseline targets: S_d = MA28_d x (H + k), the rule a planner would use without a model."""

from __future__ import annotations

import numpy as np

MA_WINDOW = 28


def trailing_mean(values: np.ndarray, window: int = MA_WINDOW) -> np.ndarray:
    """Mean of the `window` days ending at each column (inclusive), per row.

    NaN marks days before a series existed; they are skipped rather than counted as
    zero sales, so a young series is averaged over the days it actually has.
    """
    valid = ~np.isnan(values)
    filled = np.where(valid, values, 0.0)
    pad = np.zeros((values.shape[0], 1))
    csum = np.concatenate([pad, np.cumsum(filled, axis=1)], axis=1)
    ccount = np.concatenate([pad, np.cumsum(valid, axis=1)], axis=1)
    hi = np.arange(1, values.shape[1] + 1)
    lo = np.maximum(hi - window, 0)
    total = csum[:, hi] - csum[:, lo]
    count = ccount[:, hi] - ccount[:, lo]
    return np.divide(total, count, out=np.zeros_like(total), where=count > 0)


def baseline_targets(daily_ma: np.ndarray, horizon: np.ndarray, k: float) -> np.ndarray:
    """S = MA28 x (H + k) for every series (rows) and decision day (columns)."""
    cover = np.asarray(horizon, dtype=float)[:, None] + k
    return daily_ma * cover
