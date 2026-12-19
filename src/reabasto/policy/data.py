"""Turn the clean Parquet tables into the dense matrices the simulation runs on."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import polars as pl

from reabasto.config import Assumptions
from reabasto.domain import FORECAST_REQUIRED, SERIES_KEYS
from reabasto.policy.baseline import MA_WINDOW, trailing_mean
from reabasto.policy.metrics import SeriesCosts
from reabasto.policy.order_up_to import uom_decimals

QUANTILE_RE = re.compile(r"^q(\d{2})$")
MIN_SWEEP_QUANTILE = 80


@dataclass(frozen=True)
class SimInputs:
    """Everything a policy needs, aligned by series (rows) and day (columns).

    `decision_days` = [sim_start - 1, ..., sim_end]: one more than `days`, because the
    target at the end of sim_start - 1 sets the initial stock.
    """

    keys: pl.DataFrame  # store_nbr, item_nbr, family, uom, perishable, lead_time, horizon
    days: list[date]
    decision_days: list[date]
    demand: np.ndarray  # (n, len(days))
    daily_ma: np.ndarray  # (n, len(decision_days)) trailing 28-day mean sales
    costs: SeriesCosts

    @property
    def lead_times(self) -> np.ndarray:
        return self.keys["lead_time"].to_numpy()

    @property
    def horizons(self) -> np.ndarray:
        return self.keys["horizon"].to_numpy()

    @property
    def decimals(self) -> np.ndarray:
        return np.array([uom_decimals(u) for u in self.keys["uom"].to_list()])


def date_range(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def series_table(items: pl.DataFrame, sales: pl.DataFrame, assumptions: Assumptions):
    """One row per simulated series with its family parameters, in a fixed order."""
    fams = assumptions.families
    lead = {f: assumptions.lead_time(a.perishable) for f, a in fams.items()}
    horizon = {f: assumptions.horizon_days(a.perishable) for f, a in fams.items()}
    item_cols = items.select("item_nbr", "family", "uom").filter(pl.col("family").is_in(list(fams)))
    return (
        sales.select(SERIES_KEYS)
        .unique()
        .join(item_cols, on="item_nbr", how="inner")
        .with_columns(
            pl.col("family").replace_strict(lead, return_dtype=pl.Int64).alias("lead_time"),
            pl.col("family").replace_strict(horizon, return_dtype=pl.Int64).alias("horizon"),
        )
        .sort(SERIES_KEYS)
    )


def dense_matrix(
    frame: pl.DataFrame, keys: pl.DataFrame, value: str, start: date, end: date
) -> np.ndarray:
    """(n_series, n_days) of `value`; NaN where the frame has no row."""
    days = (end - start).days + 1
    idx = keys.select(SERIES_KEYS).with_row_index("row")
    cells = (
        frame.filter(pl.col("date").is_between(start, end))
        .join(idx, on=list(SERIES_KEYS), how="inner")
        .select(
            "row",
            ((pl.col("date") - pl.lit(start)).dt.total_days()).alias("col"),
            pl.col(value).cast(pl.Float64),
        )
    )
    out = np.full((keys.height, days), np.nan)
    out[cells["row"].to_numpy(), cells["col"].to_numpy()] = cells[value].to_numpy()
    return out


def load_inputs(
    sales: pl.DataFrame,
    items: pl.DataFrame,
    assumptions: Assumptions,
    only: pl.DataFrame | None = None,
) -> SimInputs:
    """`only` (store_nbr, item_nbr) restricts the run, e.g. to series that have forecasts."""
    split = assumptions.split
    keys = series_table(items, sales, assumptions)
    if only is not None:
        wanted = only.select(SERIES_KEYS).unique()
        keys = keys.join(wanted, on=list(SERIES_KEYS), how="semi").sort(SERIES_KEYS)
    days = date_range(split.sim_start, split.sim_end)
    first_decision = split.sim_start - timedelta(days=1)
    decision_days = [first_decision, *days]

    # Closed stores sell nothing: demand is zero that day, whatever the file says.
    demand_col = (
        pl.when(pl.col("store_closed")).then(0.0).otherwise(pl.col("unit_sales"))
        if "store_closed" in sales.columns
        else pl.col("unit_sales")
    )
    sales = sales.with_columns(demand_col.alias("demand"))

    history_start = first_decision - timedelta(days=MA_WINDOW - 1)
    history = dense_matrix(sales, keys, "demand", history_start, split.sim_end)
    daily_ma = trailing_mean(history)[:, -len(decision_days) :]
    demand = np.nan_to_num(history[:, -len(days) :], nan=0.0)

    fam = keys["family"].to_numpy()
    fa = assumptions.families
    costs = SeriesCosts(
        family=fam,
        unit_cost=np.array([fa[f].unit_cost_mxn for f in fam]),
        holding_pct=np.array([fa[f].holding_cost_daily_pct for f in fam]),
        stockout_margin=np.array([fa[f].stockout_margin_mxn for f in fam]),
    )
    return SimInputs(keys, days, decision_days, demand, daily_ma, costs)


def sweep_quantiles(forecasts: pl.DataFrame) -> list[str]:
    """Quantile columns at or above q80, in increasing order."""
    found = [(int(m.group(1)), c) for c in forecasts.columns if (m := QUANTILE_RE.match(c))]
    return [c for q, c in sorted(found) if q >= MIN_SWEEP_QUANTILE]


def check_forecasts(forecasts: pl.DataFrame, keys: pl.DataFrame) -> None:
    """Fail loudly on a contract mismatch instead of simulating the wrong horizon."""
    missing = [c for c in FORECAST_REQUIRED if c not in forecasts.columns]
    if missing:
        raise ValueError(f"sim_forecasts is missing columns {missing}")
    bad = (
        forecasts.join(keys.select(*SERIES_KEYS, "horizon"), on=list(SERIES_KEYS), how="inner")
        .filter(pl.col("horizon_days") != pl.col("horizon"))
        .height
    )
    if bad:
        raise ValueError(f"{bad} forecast rows have horizon_days != L + R from assumptions")


def _forward_fill(mat: np.ndarray) -> np.ndarray:
    """Replace NaN with the last non-NaN value to its left, per row."""
    idx = np.where(np.isnan(mat), 0, np.arange(mat.shape[1]))
    np.maximum.accumulate(idx, axis=1, out=idx)
    return mat[np.arange(mat.shape[0])[:, None], idx]


def target_matrix(
    forecasts: pl.DataFrame, keys: pl.DataFrame, column: str, decision_days: list[date]
) -> tuple[np.ndarray, int]:
    """S per series and decision day from one quantile column.

    A missing origin reuses the latest earlier forecast (else the next one): that is what
    an operator would do if one night's run failed. Returns the number of filled cells.
    """
    mat = dense_matrix(forecasts, keys, column, decision_days[0], decision_days[-1])
    holes = np.isnan(mat)
    n_filled = int(holes.sum())
    if n_filled:
        mat = _forward_fill(mat)
        mat = _forward_fill(mat[:, ::-1])[:, ::-1]  # leading gaps take the next forecast
    return np.nan_to_num(mat, nan=0.0), n_filled
