"""Quantile models for horizon demand, the baseline, crossing fix and calibration.

One XGBoost model per quantile (objective reg:quantileerror). XGBoost >= 2 can fit all
quantiles in one booster, but separate models are what the registry, the alias and the
explanation need: each quantile is versioned and loaded on its own, and pred_contribs on
the P50 stays a plain (rows x features) matrix. Five small fits cost seconds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from scipy.stats import norm

from reabasto.features.schema import FEATURE_COLUMNS, TARGET

QUANTILES: tuple[float, ...] = (0.5, 0.8, 0.85, 0.9, 0.95)

# Chosen on validation (fit on train only). XGBoost starts quantile models at the global
# alpha-quantile of y (~380 units for P90 here); with that start and lr 0.05 the high
# quantiles of slow movers never came down (P95 of a 3-unit series stayed > 100).
# Starting at 0 with lr 0.1 x 600 trees cut validation pinball by 6% (P90) to 21% (P95).
XGB_PARAMS: dict = {
    "n_estimators": 600,
    "learning_rate": 0.1,
    "base_score": 0.0,
    "max_depth": 6,
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}


def design_matrix(df: pl.DataFrame) -> pd.DataFrame:
    """Model inputs as float64 in the signature order; NaN marks missing history."""
    return df.select(pl.col(c).cast(pl.Float64) for c in FEATURE_COLUMNS).to_pandas()


def fit_quantile(df: pl.DataFrame, alpha: float, params: Mapping | None = None):
    model = xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=alpha, **(params or XGB_PARAMS)
    )
    model.fit(design_matrix(df), df[TARGET].to_numpy())
    return model


def fit_quantiles(
    df: pl.DataFrame, quantiles: Sequence[float] = QUANTILES, params: Mapping | None = None
) -> dict[float, xgb.XGBRegressor]:
    return {alpha: fit_quantile(df, alpha, params) for alpha in quantiles}


def predict_quantiles(models: Mapping[float, object], df: pl.DataFrame) -> np.ndarray:
    """(rows x quantiles) in ascending alpha order, clipped at 0 and without crossing."""
    x = design_matrix(df)
    raw = np.column_stack([models[a].predict(x) for a in sorted(models)])
    return fix_crossing(np.clip(raw, 0.0, None))


def fix_crossing(preds: np.ndarray) -> np.ndarray:
    """Columns sorted by alpha; each quantile is raised to at least the ones below it."""
    return np.maximum.accumulate(preds, axis=1)


def baseline_quantiles(df: pl.DataFrame, quantiles: Sequence[float] = QUANTILES) -> np.ndarray:
    """28-day moving average x H for the median. Upper quantiles add a normal safety term
    z * std_28 * sqrt(H), so the comparison against the model is not a straw man."""
    h = df["horizon_days"].to_numpy().astype(float)
    mean = df.select(pl.coalesce("ma_28", "ma_7", pl.lit(0.0))).to_series().to_numpy()
    std = df["std_28"].fill_null(0.0).to_numpy()
    cols = [mean * h + norm.ppf(a) * std * np.sqrt(h) for a in sorted(quantiles)]
    return fix_crossing(np.clip(np.column_stack(cols), 0.0, None))


def calibration_factor(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    """Smallest c such that the share of rows with y <= c * q reaches alpha.

    Rows with q = 0 cannot be rescaled: they count as covered only when y = 0.
    """
    y, q = np.asarray(y, float), np.asarray(q, float)
    positive = q > 0
    fixed_hits = int(np.sum(~positive & (y <= 0)))
    needed = int(np.ceil(alpha * len(y))) - fixed_hits
    ratios = np.sort(y[positive] / q[positive])
    if needed <= 0 or len(ratios) == 0:
        return 1.0
    return float(ratios[min(needed, len(ratios)) - 1])


def calibration_factors(
    y: np.ndarray, preds: np.ndarray, quantiles: Sequence[float] = QUANTILES
) -> dict[float, float]:
    return {a: calibration_factor(y, preds[:, i], a) for i, a in enumerate(sorted(quantiles))}


def apply_calibration(preds: np.ndarray, factors: Mapping[float, float]) -> np.ndarray:
    scale = np.array([factors[a] for a in sorted(factors)])
    return fix_crossing(preds * scale)


def leave_one_fold_out(
    y: np.ndarray, preds: np.ndarray, folds: np.ndarray, quantiles: Sequence[float] = QUANTILES
) -> np.ndarray:
    """Calibrated predictions where each fold uses factors fitted on the other folds:
    an out-of-sample check of the calibration (in-sample coverage is nominal by design)."""
    out = np.empty_like(preds)
    for f in np.unique(folds):
        rest = folds != f
        factors = calibration_factors(y[rest], preds[rest], quantiles)
        out[~rest] = apply_calibration(preds[~rest], factors)
    return out
