"""Rolling-origin backtest over the validation window, calibration and the comparison
against the baseline. Pure functions over the feature frame; no MLflow here."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl

from reabasto.domain import quantile_column
from reabasto.features.schema import TARGET
from reabasto.models.metrics import score_by_group
from reabasto.models.quantile import (
    QUANTILES,
    apply_calibration,
    baseline_quantiles,
    calibration_factors,
    fit_quantiles,
    leave_one_fold_out,
    predict_quantiles,
)
from reabasto.models.splits import weekly_folds

VARIANTS = ("model_raw", "model_cal", "model_cal_lofo", "baseline")


@dataclass
class BacktestResult:
    predictions: pl.DataFrame  # one row per scored origin, every variant's quantiles
    factors: dict[float, float]
    by_family: pl.DataFrame  # variant x family metrics
    by_fold: pl.DataFrame  # variant x fold metrics (all families)
    quantiles: tuple[float, ...] = field(default=QUANTILES)

    def metrics(self, variant: str, family: str = "ALL") -> dict[str, float]:
        frame = self.by_family.filter((pl.col("variant") == variant) & (pl.col("family") == family))
        return frame.drop("variant", "family").row(0, named=True)


def _columns(variant: str, quantiles: Sequence[float]) -> dict[float, str]:
    return {a: f"{variant}_{quantile_column(a)}" for a in quantiles}


def _with_preds(df: pl.DataFrame, variant: str, preds: np.ndarray, qs) -> pl.DataFrame:
    cols = _columns(variant, qs)
    return df.with_columns(pl.Series(cols[a], preds[:, i]) for i, a in enumerate(sorted(qs)))


def run_backtest(
    features: pl.DataFrame,
    train_start: date,
    valid_start: date,
    valid_end: date,
    quantiles: Sequence[float] = QUANTILES,
    params: Mapping | None = None,
) -> BacktestResult:
    """Weekly origins in validation. Each fold refits on targets that end before its
    first origin (the H-day gap) and scores that week's origins."""
    qs = tuple(sorted(quantiles))
    scored = []
    for fold in weekly_folds(valid_start, valid_end):
        scoring = fold.score_rows(features)
        if scoring.is_empty():
            continue
        models = fit_quantiles(fold.train_rows(features, train_start), qs, params)
        rows = scoring.select("date", "store_nbr", "item_nbr", "family", "horizon_days", TARGET)
        rows = rows.with_columns(pl.lit(fold.number).alias("fold"))
        rows = _with_preds(rows, "model_raw", predict_quantiles(models, scoring), qs)
        rows = _with_preds(rows, "baseline", baseline_quantiles(scoring, qs), qs)
        scored.append(rows)
    pred = pl.concat(scored)

    y = pred[TARGET].to_numpy()
    raw = pred.select(_columns("model_raw", qs).values()).to_numpy()
    factors = calibration_factors(y, raw, qs)
    pred = _with_preds(pred, "model_cal", apply_calibration(raw, factors), qs)
    lofo = leave_one_fold_out(y, raw, pred["fold"].to_numpy(), qs)
    pred = _with_preds(pred, "model_cal_lofo", lofo, qs)

    by_fold_frame = pred.with_columns(pl.col("fold").cast(pl.String))
    by_family, by_fold = [], []
    for variant in VARIANTS:
        cols = _columns(variant, qs)
        tag = pl.lit(variant).alias("variant")
        by_family.append(score_by_group(pred, TARGET, cols, "family").with_columns(tag))
        folds = score_by_group(by_fold_frame, TARGET, cols, "fold")
        by_fold.append(folds.filter(pl.col("fold") != "ALL").with_columns(tag))
    return BacktestResult(
        predictions=pred,
        factors=factors,
        by_family=_lead(pl.concat(by_family), "variant", "family"),
        by_fold=_lead(pl.concat(by_fold), "variant", "fold"),
        quantiles=qs,
    )


def _lead(df: pl.DataFrame, *first: str) -> pl.DataFrame:
    return df.select(*first, pl.exclude(*first))
