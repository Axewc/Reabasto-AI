import json
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from reabasto.config import Assumptions
from reabasto.policy.baseline import baseline_targets, trailing_mean
from reabasto.policy.data import load_inputs, sweep_quantiles, target_matrix
from reabasto.policy.engine import simulate
from reabasto.policy.frontier import compare_at_fill_rate, interpolate_inventory
from reabasto.policy.metrics import SeriesCosts, policy_metrics
from reabasto.policy.simulate import main, run_frontier, write_outputs

# --- engine -------------------------------------------------------------------------


def _run(demand, targets, lead=2, decimals=0):
    demand = np.atleast_2d(np.asarray(demand, dtype=float))
    targets = np.atleast_2d(np.asarray(targets, dtype=float))
    n = demand.shape[0]
    return simulate(demand, targets, np.full(n, lead), np.full(n, decimals))


def test_inventory_is_conserved_per_series():
    rng = np.random.default_rng(7)
    demand = rng.poisson(5, size=(20, 30)).astype(float)
    targets = rng.uniform(5, 40, size=(20, 31))
    r = simulate(demand, targets, rng.integers(1, 8, 20), np.zeros(20, int))
    final = r.initial + r.receipts.sum(1) - r.sold.sum(1)
    np.testing.assert_allclose(final, r.on_hand[:, -1])
    # Everything ordered either arrived or is still in transit.
    np.testing.assert_allclose(r.orders.sum(1), r.receipts.sum(1) + r.in_transit[:, -1])
    np.testing.assert_allclose(r.sold + r.lost, demand)


def test_orders_never_negative_even_when_target_drops():
    targets = [50, 50, 5, 0, 0, 30, 2, 2]
    r = _run([3, 1, 0, 0, 9, 0, 0], targets)
    assert (r.orders >= 0).all()
    assert (r.on_hand >= 0).all()


def test_zero_demand_series_orders_nothing_after_initial_and_never_stocks_out():
    r = _run(np.zeros(10), np.full(11, 12.0))
    assert r.initial[0] == 12.0
    assert r.orders.sum() == 0 and r.lost.sum() == 0
    assert (r.on_hand == 12.0).all()


def test_order_placed_end_of_day_d_is_usable_on_day_d_plus_l_plus_1():
    lead = 2
    # Start empty; S jumps to 10 at the end of day 0, so one order of 10 is placed then.
    targets = [0, 10, 10, 10, 10, 10, 10]
    demand = [0, 0, 0, 5, 0, 0]
    r = _run(demand, targets, lead=lead)
    assert r.orders[0, 0] == 10
    arrival = 0 + lead + 1
    assert r.receipts[0, arrival] == 10
    assert r.receipts[0, :arrival].sum() == 0
    assert r.on_hand[0, arrival - 1] == 0  # not usable the day before
    assert r.sold[0, arrival] == 5


def test_demand_before_arrival_is_lost():
    r = _run([0, 4, 4, 4], [0, 10, 10, 10, 10], lead=2)
    np.testing.assert_allclose(r.lost[0], [0, 4, 4, 0])


def test_kg_orders_round_to_one_decimal():
    r = _run([0.0, 0.0], [0.0, 1.23, 1.23], lead=1, decimals=1)
    assert r.orders[0, 0] == pytest.approx(1.3)


def test_targets_shape_is_checked():
    with pytest.raises(ValueError):
        _run([1, 2, 3], [5, 5, 5])


# --- baseline -------------------------------------------------------------------------


def test_trailing_mean_uses_only_data_up_to_day():
    sales = np.ones((1, 40))
    sales[0, 30] = 1000.0  # a spike on day 30 must not leak into day 29
    ma = trailing_mean(sales, window=28)
    assert ma[0, 29] == 1.0
    assert ma[0, 30] == pytest.approx((27 + 1000) / 28)


def test_trailing_mean_skips_days_before_series_start():
    sales = np.array([[np.nan, np.nan, 2.0, 4.0]])
    np.testing.assert_allclose(trailing_mean(sales, window=28)[0], [0, 0, 2, 3])


def test_baseline_target_scales_by_horizon_plus_k():
    ma = np.array([[2.0, 3.0], [1.0, 1.0]])
    np.testing.assert_allclose(baseline_targets(ma, np.array([4, 8]), 2), [[12, 18], [10, 10]])


# --- frontier -------------------------------------------------------------------------


def test_interpolates_baseline_inventory_at_model_fill_rate():
    assert interpolate_inventory([0.90, 0.95], [100, 200], 0.93) == pytest.approx(160)
    # Unordered input is fine.
    assert interpolate_inventory([0.95, 0.90], [200, 100], 0.93) == pytest.approx(160)


def test_comparison_reports_reduction_at_same_fill_rate():
    c = compare_at_fill_rate([0.90, 0.95], [100, 200], model_fill=0.93, model_inventory=120)
    assert c.in_range
    assert c.baseline_inventory_mxn == pytest.approx(160)
    assert c.diff_mxn == pytest.approx(-40)
    assert c.change_pct == pytest.approx(-25)
    assert c.texto.startswith("−25.0% inventario en MXN con el mismo fill rate")


def test_comparison_out_of_range_does_not_extrapolate():
    c = compare_at_fill_rate([0.90, 0.95], [100, 200], model_fill=0.97, model_inventory=120)
    assert not c.in_range
    assert c.baseline_inventory_mxn is None and c.change_pct is None
    assert "fuera del rango" in c.texto
    low = compare_at_fill_rate([0.90, 0.95], [100, 200], model_fill=0.85, model_inventory=50)
    assert not low.in_range


# --- metrics --------------------------------------------------------------------------


def test_metrics_per_family_and_total():
    r = _run([[2, 2], [0, 0]], [[2, 2, 2], [4, 4, 4]], lead=0)
    costs = SeriesCosts(
        family=np.array(["A", "B"]),
        unit_cost=np.array([10.0, 20.0]),
        holding_pct=np.array([0.01, 0.01]),
        stockout_margin=np.array([5.0, 5.0]),
    )
    rows = {m["family"]: m for m in policy_metrics(r, costs)}
    # A: starts with 2, sells 2 on day 0, the order of 2 (L=0) arrives on day 1.
    assert rows["A"]["fill_rate"] == 1.0 and rows["A"]["stockout_days"] == 0
    assert rows["B"]["avg_inventory_mxn"] == pytest.approx(80.0)  # 4 units x 20 MXN
    assert rows["B"]["fill_rate"] == 1.0  # no demand counts as fully served
    assert rows["total"]["avg_inventory_mxn"] == pytest.approx(80.0)
    assert rows["total"]["holding_cost_mxn"] == pytest.approx(2 * 80 * 0.01)
    assert rows["total"]["total_cost_mxn"] == pytest.approx(1.6)


# --- end to end on a tiny synthetic dataset ---------------------------------------------

SIM_START, SIM_END = date(2017, 3, 1), date(2017, 3, 21)


def _assumptions() -> Assumptions:
    fam = {"holding_cost_daily_pct": 0.001, "stockout_margin_mxn": 5.0}
    return Assumptions.model_validate(
        {
            "horizon": {"review_days": 1, "lead_time_days": {"perishable": 2, "non_perishable": 4}},
            "service_level": 0.9,
            "families": {
                "DAIRY": {"perishable": True, "unit_cost_mxn": 30.0, **fam},
                "GROCERY I": {"perishable": False, "unit_cost_mxn": 25.0, **fam},
            },
            "simulation": {"initial_inventory": "order_up_to_level", "rounding": "ceil"},
            "split": {
                "train_start": date(2016, 1, 1),
                "train_end": date(2017, 1, 31),
                "valid_start": date(2017, 2, 1),
                "valid_end": date(2017, 2, 28),
                "sim_start": SIM_START,
                "sim_end": SIM_END,
            },
        }
    )


def _synthetic():
    rng = np.random.default_rng(0)
    days = [
        date(2017, 1, 1) + timedelta(days=i) for i in range((SIM_END - date(2017, 1, 1)).days + 1)
    ]
    series = [(1, 10, 6.0), (1, 20, 3.0), (2, 10, 0.0)]  # (store, item, mean daily sales)
    sales = pl.DataFrame(
        [
            {
                "date": d,
                "store_nbr": s,
                "item_nbr": i,
                "unit_sales": float(rng.poisson(m)),
                "store_closed": False,
            }
            for s, i, m in series
            for d in days
        ],
        schema_overrides={"store_nbr": pl.Int16, "item_nbr": pl.Int32},
    )
    items = pl.DataFrame(
        {"item_nbr": [10, 20], "family": ["DAIRY", "GROCERY I"], "uom": ["PC", "PC"]},
        schema_overrides={"item_nbr": pl.Int32},
    )
    horizon = {10: 3, 20: 5}
    origins = [SIM_START - timedelta(days=1) + timedelta(days=i) for i in range(22)]
    fc = []
    for s, i, m in series:
        h = horizon[i]
        for d in origins:
            row = {"date": d, "store_nbr": s, "item_nbr": i, "horizon_days": h}
            for q, z in [(50, 0.0), (80, 0.84), (90, 1.28), (95, 1.64)]:
                row[f"q{q}"] = m * h + z * np.sqrt(m * h)
            fc.append(row)
    forecasts = pl.DataFrame(fc, schema_overrides={"store_nbr": pl.Int16, "item_nbr": pl.Int32})
    return sales, items, forecasts


def test_sweep_quantiles_keeps_q80_and_above():
    df = pl.DataFrame({c: [0.0] for c in ["q50", "q95", "q80", "q90", "qty"]})
    assert sweep_quantiles(df) == ["q80", "q90", "q95"]


def test_target_matrix_fills_missing_origins_from_previous_forecast():
    sales, items, forecasts = _synthetic()
    inputs = load_inputs(sales, items, _assumptions())
    holey = forecasts.filter(pl.col("date") != date(2017, 3, 5))
    mat, filled = target_matrix(holey, inputs.keys, "q90", inputs.decision_days)
    assert filled == inputs.keys.height
    col = inputs.decision_days.index(date(2017, 3, 5))
    np.testing.assert_allclose(mat[:, col], mat[:, col - 1])


def test_target_matrix_backfills_a_missing_first_origin():
    sales, items, forecasts = _synthetic()
    inputs = load_inputs(sales, items, _assumptions())
    holey = forecasts.filter(pl.col("date") != inputs.decision_days[0])
    mat, _ = target_matrix(holey, inputs.keys, "q90", inputs.decision_days)
    np.testing.assert_allclose(mat[:, 0], mat[:, 1])


def test_closed_store_days_have_zero_demand():
    sales, items, _ = _synthetic()
    sales = sales.with_columns(
        (pl.col("date") == date(2017, 3, 2)).alias("store_closed"),
        pl.lit(9.0).alias("unit_sales"),
    )
    inputs = load_inputs(sales, items, _assumptions())
    assert (inputs.demand[:, 1] == 0).all() and (inputs.demand[:, 0] == 9).all()


def test_run_frontier_end_to_end(tmp_path):
    sales, items, forecasts = _synthetic()
    assumptions = _assumptions()
    inputs = load_inputs(sales, items, assumptions, only=forecasts)
    assert inputs.demand.shape == (3, 21)
    run = run_frontier(inputs, forecasts, assumptions)

    model = run.frontier.filter(pl.col("policy") == "model")
    assert set(model["label"]) == {"q80", "q90", "q95"}
    assert set(run.frontier["family"]) == {"DAIRY", "GROCERY I", "total"}
    totals = model.filter(pl.col("family") == "total").sort("param")
    # Higher quantiles hold more stock.
    assert totals["avg_inventory_mxn"].is_sorted()

    s = run.summary
    assert s["comparison_point"] == "q90" and set(s["by_family"]) == {"DAIRY", "GROCERY I"}
    assert s["baseline_k"][0] == 0 and s["n_series"] == 3
    assert "assumptions" in s and "headline" in s

    paths = write_outputs(run, tmp_path / "results")
    assert all(p.exists() for p in paths.values())
    assert json.loads(paths["summary"].read_text())["comparison_point"] == "q90"
    assert pl.read_parquet(paths["frontier"]).height == run.frontier.height


def test_cli_fails_clearly_without_forecasts(tmp_path, capsys):
    assert main(["--data-dir", str(tmp_path)]) == 2
    assert "sim_forecasts.parquet" in capsys.readouterr().err
