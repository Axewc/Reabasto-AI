"""Daily-review order-up-to policy: S is the calibrated P90 of horizon demand.

Pure functions shared by the 12-week simulation and the live `/plan/run`.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from reabasto.domain import Forecast, Proposal

UOM_DECIMALS = {"PC": 0, "KG": 1}
DISPLAY_DECIMALS = 1
# Coverage is reported in days; with no expected demand it would be infinite.
MAX_COVERAGE_DAYS = 999.0
# Float noise such as 7.000000000001 must not round a whole unit up.
_EPS = 1e-9


def uom_decimals(uom: str) -> int:
    try:
        return UOM_DECIMALS[uom]
    except KeyError as exc:
        raise ValueError(f"unknown uom {uom!r}; expected one of {sorted(UOM_DECIMALS)}") from exc


def round_array(qty: np.ndarray, decimals: np.ndarray | int, mode: str = "ceil") -> np.ndarray:
    """Round quantities to `decimals` places; vectorised so the simulation shares it."""
    scale = 10.0 ** np.asarray(decimals)
    if mode == "ceil":
        return np.ceil(np.asarray(qty) * scale - _EPS) / scale
    if mode == "round":
        return np.round(np.asarray(qty) * scale) / scale
    raise ValueError(f"unknown rounding mode {mode!r}; expected 'ceil' or 'round'")


def round_quantity(qty: float, uom: str, mode: str = "ceil") -> float:
    """Round an order quantity to what can be ordered: whole PC, KG to 0.1."""
    return float(round_array(np.asarray(qty, dtype=float), uom_decimals(uom), mode))


def inventory_position(on_hand: float, in_transit: float) -> float:
    """What the next order must top up: stock on the shelf plus stock already ordered."""
    return on_hand + in_transit


def order_quantity(target: float, position: float, uom: str, mode: str = "ceil") -> float:
    """max(0, S - position), rounded by unit of measure."""
    return max(0.0, round_quantity(target - position, uom, mode))


def coverage_days(stock: float, p50: float, horizon_days: int) -> float:
    """Days `stock` lasts at the expected daily rate p50 / H, capped for zero demand."""
    if stock <= 0:
        return 0.0
    daily = p50 / horizon_days if horizon_days > 0 else 0.0
    if daily <= 0:
        return MAX_COVERAGE_DAYS
    return min(stock / daily, MAX_COVERAGE_DAYS)


def _r(x: float) -> float:
    return round(x, DISPLAY_DECIMALS) + 0.0  # + 0.0 turns -0.0 into 0.0


def build_proposal(
    forecast: Forecast,
    on_hand: float,
    in_transit: float,
    *,
    familia: str,
    uom: str,
    lead_time: int,
    calibration: float = 1.0,
) -> Proposal:
    """Turn a horizon forecast and the stock snapshot into a fully derived proposal.

    Numbers are rounded for display *before* deriving the rest, so every figure the
    LLM quotes can be reproduced from the others (posicion = existencia + en_transito,
    cantidad = max(0, nivel_objetivo - posicion) rounded by uom, ...).
    """
    p50 = _r(forecast.p50)
    p90 = _r(forecast.p90)
    # Calibration can in principle push S below the median; never protect less than p50.
    target = _r(max(forecast.p90 * calibration, forecast.p50))
    existencia = _r(on_hand)
    en_transito = _r(in_transit)
    posicion = _r(inventory_position(existencia, en_transito))
    cantidad = order_quantity(target, posicion, uom)
    horizon = forecast.horizonte_dias
    uom_literal: Literal["PC", "KG"] = "KG" if uom == "KG" else "PC"
    return Proposal(
        fecha=forecast.fecha,
        tienda=forecast.tienda,
        sku=forecast.sku,
        familia=familia,
        uom=uom_literal,
        existencia=existencia,
        en_transito=en_transito,
        posicion=posicion,
        lead_time_dias=lead_time,
        horizonte_dias=horizon,
        p50=p50,
        p90=p90,
        nivel_objetivo=target,
        cantidad=cantidad,
        dias_cobertura=_r(coverage_days(posicion + cantidad, p50, horizon)),
        diferencia_vs_p50=_r(target - p50),
        factores=list(forecast.factores),
        modelo_version=forecast.modelo_version,
    )
