"""Vectorised day-by-day inventory simulation of an order-up-to policy.

Follows the timing convention in `reabasto.domain`: each day t receives the orders
due that morning, sells min(demand, on_hand), loses the rest, and at the end of the
day orders up to S_t. An order placed at the end of day t is usable from the start of
day t + L + 1. All series advance together, one numpy step per day.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reabasto.policy.order_up_to import round_array


@dataclass(frozen=True)
class SimResult:
    """Per series (rows) and simulated day (columns)."""

    initial: np.ndarray  # on hand at the start of the first day
    receipts: np.ndarray  # arrived at the start of the day
    sold: np.ndarray
    lost: np.ndarray
    on_hand: np.ndarray  # end of day, after sales
    in_transit: np.ndarray  # end of day, after the day's order
    orders: np.ndarray  # placed at the end of the day


def simulate(
    demand: np.ndarray,
    targets: np.ndarray,
    lead_times: np.ndarray,
    decimals: np.ndarray,
    rounding: str = "ceil",
) -> SimResult:
    """Run the policy over `demand` (n_series, n_days).

    `targets` has n_days + 1 columns: column 0 is S at the end of the day before the
    first simulated day (it sets the initial stock, nothing in transit) and column
    t + 1 is S at the end of simulated day t.
    """
    n, days = demand.shape
    if targets.shape != (n, days + 1):
        raise ValueError(f"targets must be {(n, days + 1)}, got {targets.shape}")
    lead_times = np.asarray(lead_times, dtype=np.int64)
    decimals = np.asarray(decimals, dtype=np.int64)
    rows = np.arange(n)

    on_hand = round_array(np.maximum(targets[:, 0], 0.0), decimals, rounding)
    initial = on_hand.copy()
    in_transit = np.zeros(n)
    # Arrivals due beyond the horizon still land in this buffer and stay in transit.
    pipeline = np.zeros((n, days + int(lead_times.max(initial=0)) + 2))

    out = {k: np.zeros((n, days)) for k in SimResult.__dataclass_fields__ if k != "initial"}
    for t in range(days):
        arriving = pipeline[:, t]
        on_hand = on_hand + arriving
        in_transit = in_transit - arriving
        sold = np.minimum(demand[:, t], on_hand)
        on_hand = on_hand - sold
        position = on_hand + in_transit
        qty = np.maximum(round_array(targets[:, t + 1] - position, decimals, rounding), 0.0)
        pipeline[rows, t + lead_times + 1] += qty
        in_transit = in_transit + qty

        out["receipts"][:, t] = arriving
        out["sold"][:, t] = sold
        out["lost"][:, t] = demand[:, t] - sold
        out["on_hand"][:, t] = on_hand
        out["in_transit"][:, t] = in_transit
        out["orders"][:, t] = qty
    return SimResult(initial=initial, **out)
