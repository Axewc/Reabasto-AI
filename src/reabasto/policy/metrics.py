"""Business metrics of one simulated policy, per family and in total."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reabasto.policy.engine import SimResult

TOTAL = "total"


@dataclass(frozen=True)
class SeriesCosts:
    """Per-series cost parameters, aligned with the simulation rows."""

    family: np.ndarray  # str labels
    unit_cost: np.ndarray  # MXN per unit
    holding_pct: np.ndarray  # share of unit cost per day held
    stockout_margin: np.ndarray  # MXN lost per unit not sold


def _summarise(result: SimResult, costs: SeriesCosts, mask: np.ndarray) -> dict:
    on_hand = result.on_hand[mask]
    unit_cost = costs.unit_cost[mask][:, None]
    value = on_hand * unit_cost
    demand = float(result.sold[mask].sum() + result.lost[mask].sum())
    sold = float(result.sold[mask].sum())
    lost = result.lost[mask]
    holding = float((value * costs.holding_pct[mask][:, None]).sum())
    stockout = float((lost * costs.stockout_margin[mask][:, None]).sum())
    return {
        "n_series": int(mask.sum()),
        # Sum over series of the mean end-of-day stock value: the money tied up on average.
        "avg_inventory_mxn": float(value.sum(axis=0).mean()) if value.size else 0.0,
        "fill_rate": sold / demand if demand > 0 else 1.0,
        "stockout_days": int((lost > 0).sum()),
        "demand_units": demand,
        "sold_units": sold,
        "lost_units": float(lost.sum()),
        "holding_cost_mxn": holding,
        "stockout_cost_mxn": stockout,
        "total_cost_mxn": holding + stockout,
    }


def policy_metrics(result: SimResult, costs: SeriesCosts) -> list[dict]:
    """One row per family plus a `total` row."""
    rows = [
        {"family": fam, **_summarise(result, costs, costs.family == fam)}
        for fam in sorted(set(costs.family.tolist()))
    ]
    rows.append({"family": TOTAL, **_summarise(result, costs, np.ones(len(costs.family), bool))})
    return rows
