"""Compare the model and the baseline at the same fill rate.

Comparing raw policies would mix two effects (more stock buys more service), so the
baseline curve inventory-vs-fill-rate is interpolated at the model's fill rate.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

# Fill rates are ratios; this absorbs float noise at the ends of the baseline range.
_TOL = 1e-9


@dataclass(frozen=True)
class Comparison:
    fill_rate: float
    model_inventory_mxn: float
    baseline_inventory_mxn: float | None
    diff_mxn: float | None  # model - baseline; negative = the model holds less stock
    change_pct: float | None  # diff / baseline x 100
    in_range: bool
    baseline_fill_min: float
    baseline_fill_max: float
    texto: str

    def to_dict(self) -> dict:
        return asdict(self)


def interpolate_inventory(
    fill_rates: Sequence[float], inventories: Sequence[float], fill: float
) -> float | None:
    """Baseline inventory at `fill`, or None when `fill` is outside the curve (no
    extrapolation)."""
    x = np.asarray(fill_rates, dtype=float)
    y = np.asarray(inventories, dtype=float)
    if x.size == 0 or fill < x.min() - _TOL or fill > x.max() + _TOL:
        return None
    order = np.lexsort((y, x))
    return float(np.interp(fill, x[order], y[order]))


def headline_text(change_pct: float, fill: float) -> str:
    sign = "−" if change_pct < 0 else "+"
    return f"{sign}{abs(change_pct):.1f}% inventario en MXN con el mismo fill rate ({fill:.1%})"


def compare_at_fill_rate(
    baseline_fill: Sequence[float],
    baseline_inventory: Sequence[float],
    model_fill: float,
    model_inventory: float,
) -> Comparison:
    fills = np.asarray(baseline_fill, dtype=float)
    lo = float(fills.min()) if fills.size else float("nan")
    hi = float(fills.max()) if fills.size else float("nan")
    base = interpolate_inventory(fills, baseline_inventory, model_fill)
    if base is None:
        texto = (
            f"El fill rate del modelo ({model_fill:.1%}) está fuera del rango del baseline "
            f"({lo:.1%}–{hi:.1%}); no se extrapola."
        )
        return Comparison(model_fill, model_inventory, None, None, None, False, lo, hi, texto)
    diff = model_inventory - base
    if base <= 0:
        texto = "El baseline no tiene inventario en ese fill rate; no hay porcentaje."
        return Comparison(model_fill, model_inventory, base, diff, None, True, lo, hi, texto)
    pct = diff / base * 100
    return Comparison(
        model_fill, model_inventory, base, diff, pct, True, lo, hi, headline_text(pct, model_fill)
    )
