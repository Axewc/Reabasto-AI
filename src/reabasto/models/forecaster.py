"""Serving: calibrated quantile forecasts from the registered models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date

import numpy as np
import polars as pl

from reabasto.domain import FORECAST_KEYS, Forecast, quantile_column
from reabasto.features.engine import FeatureEngine
from reabasto.features.schema import FEATURE_COLUMNS, load_glossary
from reabasto.models.factors import contributions, top_factors
from reabasto.models.quantile import apply_calibration, design_matrix, predict_quantiles
from reabasto.models.registry import CHAMPION, LoadedModels, load_registered


def calibrated_frame(features: pl.DataFrame, loaded: LoadedModels) -> pl.DataFrame:
    """Keys, horizon_days and one calibrated column per loaded quantile (q50, q90, ...)."""
    qs = sorted(loaded.models)
    preds = apply_calibration(predict_quantiles(loaded.models, features), loaded.factors)
    out = features.select(*FORECAST_KEYS, pl.col("horizon_days").cast(pl.Int32))
    return out.with_columns(
        pl.Series(quantile_column(a), np.round(preds[:, i], 4)) for i, a in enumerate(qs)
    )


class ChampionForecaster:
    """reabasto.domain.DemandForecaster backed by `models:/reabasto-demand-pNN@champion`."""

    def __init__(
        self,
        engine: FeatureEngine,
        client,
        alias: str = CHAMPION,
        quantiles: Sequence[float] = (0.5, 0.9),
        glossary: Mapping[str, str] | None = None,
    ):
        self.engine = engine
        self.loaded = load_registered(client, quantiles, alias)
        self.glossary = dict(glossary or load_glossary())
        self.version = self.loaded.version

    def forecast(self, day: date) -> list[Forecast]:
        features = self.engine.features(start=day, end=day)
        if features.is_empty():
            return []
        frame = calibrated_frame(features, self.loaded)
        contribs = contributions(self.loaded.models[0.5], design_matrix(features))
        factors = top_factors(
            contribs, FEATURE_COLUMNS, self.glossary, scale=self.loaded.factors[0.5]
        )
        return [
            Forecast(
                fecha=row["date"],
                tienda=row["store_nbr"],
                sku=row["item_nbr"],
                horizonte_dias=row["horizon_days"],
                p50=row["q50"],
                p90=row["q90"],
                factores=row_factors,
                modelo_version=self.version,
            )
            for row, row_factors in zip(frame.iter_rows(named=True), factors, strict=True)
        ]
