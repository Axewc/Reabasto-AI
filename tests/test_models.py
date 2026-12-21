from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
import xgboost as xgb

from reabasto.config import Split, load_assumptions
from reabasto.domain import Factor
from reabasto.features.engine import DuckDBEngine
from reabasto.features.schema import FEATURE_COLUMNS
from reabasto.models.backtest import run_backtest
from reabasto.models.factors import contributions, top_factors
from reabasto.models.metrics import coverage, pinball, score_by_group, wape
from reabasto.models.quantile import (
    apply_calibration,
    baseline_quantiles,
    calibration_factor,
    design_matrix,
    fit_quantile,
    fix_crossing,
    leave_one_fold_out,
)
from reabasto.models.registry import artifact_location_for, champion_gate, model_name
from reabasto.models.splits import labelled_rows, target_end, weekly_folds

TINY = {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.3, "random_state": 0, "n_jobs": 1}
SPLIT = Split(
    train_start=date(2016, 1, 1),
    train_end=date(2016, 3, 10),
    valid_start=date(2016, 3, 11),
    valid_end=date(2016, 4, 7),
    sim_start=date(2016, 4, 8),
    sim_end=date(2016, 4, 30),
)


def synthetic_engine(seed: int = 7) -> DuckDBEngine:
    """2 stores x 2 items (one perishable), weekly pattern plus noise, Jan..Apr 2016."""
    rng = np.random.default_rng(seed)
    rows = []
    day = SPLIT.train_start
    while day <= SPLIT.sim_end:
        for store in (1, 2):
            for item, level in ((100, 20.0), (200, 8.0)):
                weekly = 1.5 if day.weekday() >= 4 else 1.0
                promo = day.day in (10, 11, 12)
                mean = level * weekly * (1.8 if promo else 1.0) * store
                rows.append((day, store, item, float(rng.poisson(mean)), promo))
        day += timedelta(days=1)
    sales = pl.DataFrame(
        rows,
        schema={
            "date": pl.Date,
            "store_nbr": pl.Int16,
            "item_nbr": pl.Int32,
            "unit_sales": pl.Float64,
            "onpromotion": pl.Boolean,
        },
        orient="row",
    )
    sources = {
        "sales_daily": sales,
        "items": pl.DataFrame(
            {"item_nbr": [100, 200], "family": ["GROCERY I", "DAIRY"], "perishable": [0, 1]}
        ),
        "stores": pl.DataFrame(
            {"store_nbr": [1, 2], "city": ["Quito", "Quito"], "state": ["Pichincha"] * 2}
        ),
        "holidays_events": pl.DataFrame(
            {
                "date": [date(2016, 2, 8)],
                "type": ["Holiday"],
                "locale": ["National"],
                "locale_name": ["Ecuador"],
                "transferred": [False],
            }
        ),
    }
    return DuckDBEngine(sources, {0: 8, 1: 4})


@pytest.fixture(scope="module")
def features() -> pl.DataFrame:
    return synthetic_engine().features()


# --- metrics -------------------------------------------------------------------------


def test_wape_pinball_and_coverage_on_known_numbers():
    y = np.array([10.0, 0.0, 30.0])
    q = np.array([8.0, 2.0, 30.0])
    assert wape(y, q) == pytest.approx(4 / 40)
    # under by 2 costs 0.9 * 2; over by 2 costs 0.1 * 2; exact costs 0
    assert pinball(y, q, 0.9) == pytest.approx((1.8 + 0.2 + 0) / 3)
    assert coverage(y, q) == pytest.approx(2 / 3)


def test_score_by_group_has_overall_and_family_rows():
    df = pl.DataFrame({"family": ["A", "A", "B"], "y": [1.0, 2.0, 3.0], "p": [1.0, 2.0, 0.0]})
    out = score_by_group(df, "y", {0.5: "p"})
    assert out["family"].to_list() == ["ALL", "A", "B"]
    assert out.filter(pl.col("family") == "A")["wape_q50"].item() == 0.0
    assert out.filter(pl.col("family") == "B")["coverage_q50"].item() == 0.0


# --- splits --------------------------------------------------------------------------


def test_labelled_rows_keep_the_whole_target_window_inside_the_segment(features):
    rows = labelled_rows(features, SPLIT.train_start, SPLIT.train_end)
    assert rows.select(target_end().max()).item() <= SPLIT.train_end
    # the last perishable origin is 4 days before the end, the last dry one 8 days
    last = rows.group_by("horizon_days").agg(pl.col("date").max()).sort("horizon_days")
    end = SPLIT.train_end
    assert last["date"].to_list() == [end - timedelta(days=4), end - timedelta(days=8)]


def test_weekly_folds_never_train_on_targets_of_scored_days(features):
    folds = weekly_folds(SPLIT.valid_start, SPLIT.valid_end)
    assert [f.cutoff for f in folds] == [
        SPLIT.valid_start + timedelta(days=7 * i) for i in range(4)
    ]
    for fold in folds:
        train = fold.train_rows(features, SPLIT.train_start)
        scored = fold.score_rows(features)
        assert train.select(target_end().max()).item() < fold.cutoff
        if not scored.is_empty():
            assert scored["date"].min() >= fold.cutoff
            assert scored["date"].max() <= fold.origin_end
            assert scored.select(target_end().max()).item() <= SPLIT.valid_end


# --- quantiles, crossing, calibration, baseline ---------------------------------------


def test_fix_crossing_raises_upper_quantiles():
    preds = np.array([[5.0, 4.0, 6.0], [1.0, 2.0, 1.5]])
    assert fix_crossing(preds).tolist() == [[5.0, 5.0, 6.0], [1.0, 2.0, 2.0]]


def test_calibration_factor_reaches_nominal_coverage():
    rng = np.random.default_rng(0)
    y = rng.gamma(2.0, 10.0, size=2000)
    q = np.full_like(y, np.quantile(y, 0.8))  # a P90 that only covers 80%
    c = calibration_factor(y, q, 0.9)
    assert c > 1
    assert coverage(y, c * q) == pytest.approx(0.9, abs=1e-3)
    assert coverage(y, 0.999 * c * q) < 0.9  # smallest such factor


def test_calibration_factor_handles_zero_forecasts():
    y = np.array([0.0, 0.0, 5.0, 10.0])
    q = np.array([0.0, 0.0, 10.0, 10.0])
    assert calibration_factor(y, q, 0.5) == 1.0  # the two zeros already give 50%
    assert calibration_factor(y, q, 1.0) == pytest.approx(1.0)


def test_apply_calibration_keeps_quantiles_ordered():
    out = apply_calibration(np.array([[10.0, 11.0]]), {0.5: 1.2, 0.9: 1.0})
    assert out.tolist() == [[12.0, 12.0]]


def test_leave_one_fold_out_uses_other_folds_only():
    y = np.array([10.0, 10.0, 20.0, 20.0])
    preds = np.array([[10.0], [10.0], [10.0], [10.0]])
    folds = np.array([0, 0, 1, 1])
    out = leave_one_fold_out(y, preds, folds, (0.9,))
    assert out[:, 0].tolist() == [20.0, 20.0, 10.0, 10.0]


def test_baseline_is_28_day_mean_times_horizon(features):
    rows = labelled_rows(features, SPLIT.valid_start, SPLIT.valid_end)
    base = baseline_quantiles(rows, (0.5, 0.9))
    expected = (rows["ma_28"] * rows["horizon_days"]).to_numpy()
    assert np.allclose(base[:, 0], expected)
    assert np.all(base[:, 1] >= base[:, 0])


# --- factors -------------------------------------------------------------------------


def test_contributions_add_up_and_top_factors_are_translated(features):
    rows = labelled_rows(features, SPLIT.train_start, SPLIT.train_end)
    model = fit_quantile(rows, 0.5, TINY)
    x = design_matrix(rows.head(20))
    contribs = contributions(model, x)
    assert contribs.shape == (20, len(FEATURE_COLUMNS))
    full = model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)
    assert np.allclose(full.sum(axis=1), model.predict(x), atol=1e-3)

    glossary = {"lag_7": "venta de hace una semana"}
    names = ["lag_7", "ma_7", "perishable", "dow"]
    out = top_factors(np.array([[1.0, -5.0, 50.0, 2.0]]), names, glossary, scale=2)
    assert out == [
        [
            Factor(feature="ma_7", nombre="ma_7", direccion="baja", unidades=10.0),
            Factor(feature="dow", nombre="dow", direccion="sube", unidades=4.0),
            Factor(
                feature="lag_7", nombre="venta de hace una semana", direccion="sube", unidades=2.0
            ),
        ]
    ]


# --- registry conventions ------------------------------------------------------------


def test_model_names_and_artifact_location():
    assert model_name(0.5) == "reabasto-demand-p50"
    assert model_name(0.9) == "reabasto-demand-p90"
    assert model_name(0.85) == "reabasto-demand-p85"
    assert artifact_location_for("sqlite:////srv/app/mlflow.db") == "file:///srv/app/mlruns"
    assert artifact_location_for("http://mlflow:5000") is None


def test_champion_gate():
    base = {"pinball_q50": 10.0, "pinball_q90": 8.0, "coverage_q90": 0.80}
    good = {"pinball_q50": 9.0, "pinball_q90": 7.0, "coverage_q90": 0.88}
    assert champion_gate(good, base) == (True, [])
    ok, reasons = champion_gate({**good, "coverage_q90": 0.86}, base)
    assert not ok and "coverage_q90" in reasons[0]
    ok, reasons = champion_gate({**good, "pinball_q50": 11.0}, base)
    assert not ok and "pinball_q50" in reasons[0]


# --- backtest ------------------------------------------------------------------------


def test_backtest_scores_validation_only_and_calibrates(features):
    result = run_backtest(
        features, SPLIT.train_start, SPLIT.valid_start, SPLIT.valid_end, (0.5, 0.9), TINY
    )
    pred = result.predictions
    assert pred["date"].min() >= SPLIT.valid_start
    assert pred.select(target_end().max()).item() <= SPLIT.valid_end
    assert set(result.by_family["variant"]) == {
        "model_raw",
        "model_cal",
        "model_cal_lofo",
        "baseline",
    }
    assert set(result.by_family["family"]) == {"ALL", "DAIRY", "GROCERY I"}
    cal = result.metrics("model_cal")
    assert cal["coverage_q90"] >= 0.9
    assert (pred["model_cal_q90"] >= pred["model_cal_q50"]).all()
    assert set(result.factors) == {0.5, 0.9}
    assert result.by_fold["fold"].n_unique() == len(pred["fold"].unique())


def test_assumptions_split_shape():
    # Guard: training code reads these names from config/assumptions.yaml.
    split = load_assumptions().split
    assert split.train_end < split.valid_start < split.valid_end < split.sim_start


# --- MLflow: train, register, alias, serve ---------------------------------------------


def test_train_registers_models_and_champion_forecaster_serves_them(tmp_path, features):
    from reabasto.models.forecaster import ChampionForecaster
    from reabasto.models.registry import CHAMPION, connect
    from reabasto.models.train import train

    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    assumptions = load_assumptions().model_copy(update={"split": SPLIT})
    summary = train(
        features,
        assumptions,
        uri,
        artifact_location_for(uri),
        quantiles=(0.5, 0.9),
        params=TINY,
    )
    assert summary["registered_versions"] == {
        "reabasto-demand-p50": "1",
        "reabasto-demand-p90": "1",
    }
    assert (tmp_path / "mlruns").is_dir()  # artifacts next to the db, not in the cwd

    client = connect(uri)
    run = client.get_run(summary["run_id"])
    assert float(run.data.params["calib_q90"]) == pytest.approx(
        summary["calibration_factors"]["q90"]
    )
    assert "backtest" in {a.path for a in client.list_artifacts(summary["run_id"])}
    mv = client.get_model_version("reabasto-demand-p90", "1")
    assert float(mv.tags["calibration_factor"]) == pytest.approx(
        summary["calibration_factors"]["q90"]
    )
    has_alias = CHAMPION in client.get_registered_model("reabasto-demand-p90").aliases
    assert has_alias == summary["champion_alias_moved"]

    for name in ("reabasto-demand-p50", "reabasto-demand-p90"):
        client.set_registered_model_alias(name, CHAMPION, "1")
    forecaster = ChampionForecaster(synthetic_engine(), client)
    day = SPLIT.sim_start
    forecasts = forecaster.forecast(day)

    assert len(forecasts) == 4  # 2 stores x 2 items
    assert forecaster.version == "reabasto-demand-p50:v1,reabasto-demand-p90:v1"
    for f in forecasts:
        assert f.fecha == day and f.p90 >= f.p50 >= 0
        assert f.horizonte_dias == (4 if f.sku == 200 else 8)
        assert len(f.factores) == 3
        assert all(factor.nombre for factor in f.factores)
        assert f.modelo_version == forecaster.version
