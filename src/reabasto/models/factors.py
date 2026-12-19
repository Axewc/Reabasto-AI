"""Per-prediction drivers from XGBoost contributions (pred_contribs, SHAP-like)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import xgboost as xgb

from reabasto.domain import Factor


def contributions(model: xgb.XGBRegressor, x: pd.DataFrame) -> np.ndarray:
    """(rows x features) additive contributions; the bias column is dropped.

    With reg:quantileerror the link is the identity, so contributions are in units and
    bias + sum(contributions) equals the raw prediction.
    """
    contribs = model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)
    return contribs[:, :-1]


def top_factors(
    contribs: np.ndarray,
    feature_names: Sequence[str],
    glossary: Mapping[str, str],
    k: int = 3,
    scale: float = 1.0,
) -> list[list[Factor]]:
    """The k largest |contribution| per row, as business-language factors.

    `scale` is the P50 calibration factor, so units match the calibrated P50.
    """
    order = np.argsort(-np.abs(contribs), axis=1, kind="stable")[:, :k]
    rows = []
    for i, idx in enumerate(order):
        rows.append(
            [
                Factor(
                    feature=feature_names[j],
                    nombre=glossary.get(feature_names[j], feature_names[j]),
                    direccion="sube" if contribs[i, j] >= 0 else "baja",
                    unidades=round(float(abs(contribs[i, j]) * scale), 2),
                )
                for j in idx
            ]
        )
    return rows
