"""`make train`: backtest, calibrate, refit on train+valid, log and register in MLflow.

The sim segment is never read here: every row used has its target window ending on or
before valid_end.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
import mlflow
import mlflow.xgboost
import polars as pl
from mlflow.models import infer_signature

from reabasto.config import Assumptions, Settings, load_assumptions
from reabasto.domain import quantile_column
from reabasto.features.engine import make_engine
from reabasto.features.render import horizons_from_assumptions
from reabasto.features.schema import FEATURE_COLUMNS
from reabasto.models.backtest import BacktestResult, run_backtest
from reabasto.models.quantile import QUANTILES, XGB_PARAMS, design_matrix, fit_quantiles
from reabasto.models.registry import (
    CHAMPION,
    artifact_location_for,
    champion_gate,
    connect,
    ensure_experiment,
    model_name,
)
from reabasto.models.splits import labelled_rows

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GATE_VARIANT = "model_cal_lofo"  # calibrated, but scored out of sample


def _slug(text: str) -> str:
    return text.lower().replace(" ", "_")


def flat_metrics(result: BacktestResult) -> dict[str, float]:
    """variant.family.metric -> value, e.g. model_cal_lofo.dairy.coverage_q90."""
    out = {}
    for row in result.by_family.iter_rows(named=True):
        prefix = f"{row['variant']}.{_slug(row['family'])}"
        for key, value in row.items():
            if key not in ("variant", "family") and value is not None:
                out[f"{prefix}.{key}"] = float(value)
    return out


def coverage_plot(result: BacktestResult, path: Path) -> None:
    qs = list(result.quantiles)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(qs, qs, color="grey", linestyle=":", label="nominal")
    for variant, label in [
        ("model_raw", "modelo sin calibrar"),
        ("model_cal_lofo", "modelo calibrado (fuera de muestra)"),
        ("baseline", "baseline promedio móvil"),
    ]:
        m = result.metrics(variant)
        ax.plot(qs, [m[f"coverage_{quantile_column(a)}"] for a in qs], marker="o", label=label)
    ax.set_xlabel("cuantil nominal")
    ax.set_ylabel("cobertura empírica en validación")
    ax.set_title("Cobertura por cuantil (backtest semanal)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def importance_plot(model, path: Path) -> None:
    gain = model.get_booster().get_score(importance_type="gain")
    items = sorted(((gain.get(f, 0.0), f) for f in FEATURE_COLUMNS), reverse=False)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh([f for _, f in items], [g for g, _ in items])
    ax.set_xlabel("ganancia media (gain)")
    ax.set_title("Importancia de features, modelo P50")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def log_and_register(
    result: BacktestResult,
    final_models: Mapping[float, object],
    final_rows: pl.DataFrame,
    params: Mapping,
    assumptions: Assumptions,
    gate: tuple[bool, list[str]],
) -> dict:
    split = assumptions.split
    run_params = {
        **{f"xgb_{k}": v for k, v in params.items()},
        "quantiles": ",".join(str(a) for a in result.quantiles),
        "features": ",".join(FEATURE_COLUMNS),
        "horizons": json.dumps(horizons_from_assumptions(assumptions)),
        "train_start": split.train_start,
        "train_end": split.train_end,
        "valid_start": split.valid_start,
        "valid_end": split.valid_end,
        "final_fit_rows": final_rows.height,
        "final_fit_last_origin": str(final_rows["date"].max()),
        "gate_variant": GATE_VARIANT,
        **{f"calib_{quantile_column(a)}": round(f, 6) for a, f in result.factors.items()},
    }
    mlflow.log_params(run_params)
    mlflow.log_metrics(flat_metrics(result))
    for row in result.by_fold.iter_rows(named=True):
        step = int(row["fold"])
        for key in ("wape_q50", "pinball_q50", "pinball_q90", "coverage_q90"):
            mlflow.log_metric(f"fold.{row['variant']}.{key}", float(row[key]), step=step)

    passed, reasons = gate
    mlflow.set_tags({"champion_gate": "passed" if passed else "failed"})
    if reasons:
        mlflow.set_tag("champion_gate_reasons", "; ".join(reasons))

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        result.by_family.write_csv(tmpdir / "backtest_by_family.csv")
        result.by_fold.write_csv(tmpdir / "backtest_by_fold.csv")
        result.predictions.write_parquet(tmpdir / "backtest_predictions.parquet")
        coverage_plot(result, tmpdir / "coverage.png")
        importance_plot(final_models[0.5], tmpdir / "feature_importance_p50.png")
        mlflow.log_artifacts(str(tmpdir), artifact_path="backtest")

    x = design_matrix(final_rows)
    example = x.head(5)
    registered = {}
    for alpha, model in sorted(final_models.items()):
        signature = infer_signature(example, model.predict(example))
        info = mlflow.xgboost.log_model(
            model,
            name=f"p{quantile_column(alpha)[1:]}",
            signature=signature,
            input_example=example,
            registered_model_name=model_name(alpha),
        )
        registered[alpha] = str(info.registered_model_version)
    return registered


def tag_and_promote(
    client, registered: Mapping[float, str], factors: Mapping[float, float], passed: bool
) -> None:
    for alpha, version in registered.items():
        name = model_name(alpha)
        client.set_model_version_tag(name, version, "quantile", str(alpha))
        client.set_model_version_tag(name, version, "calibration_factor", str(factors[alpha]))
        if passed:
            client.set_registered_model_alias(name, CHAMPION, version)


def train(
    features: pl.DataFrame,
    assumptions: Assumptions,
    tracking_uri: str,
    artifact_location: str | None = None,
    quantiles: Sequence[float] = QUANTILES,
    params: Mapping | None = None,
) -> dict:
    params = dict(params or XGB_PARAMS)
    split = assumptions.split
    result = run_backtest(
        features, split.train_start, split.valid_start, split.valid_end, quantiles, params
    )
    gate = champion_gate(result.metrics(GATE_VARIANT), result.metrics("baseline"))

    final_rows = labelled_rows(features, split.train_start, split.valid_end)
    final_models = fit_quantiles(final_rows, result.quantiles, params)

    client = connect(tracking_uri)
    experiment_id = ensure_experiment(client, artifact_location)
    with mlflow.start_run(experiment_id=experiment_id, run_name="quantile-xgb") as run:
        registered = log_and_register(result, final_models, final_rows, params, assumptions, gate)
    tag_and_promote(client, registered, result.factors, gate[0])
    return {
        "run_id": run.info.run_id,
        "registered_versions": {model_name(a): v for a, v in registered.items()},
        "calibration_factors": {quantile_column(a): f for a, f in result.factors.items()},
        "champion_alias_moved": gate[0],
        "gate_reasons": gate[1],
        "result": result,
    }


def report(summary: dict) -> str:
    result: BacktestResult = summary["result"]
    cols = ["variant", "family", "n", "wape_q50", "pinball_q50", "pinball_q90"]
    cols += [f"coverage_{quantile_column(a)}" for a in result.quantiles]
    fam = result.by_family.select(cols).with_columns(pl.col(pl.Float64).round(3))
    fold_cols = ["variant", "fold", "n", "wape_q50", "pinball_q50", "pinball_q90", "coverage_q90"]
    folds = result.by_fold.filter(pl.col("variant").is_in(["model_raw", "baseline"]))
    folds = (
        folds.select(fold_cols).sort("fold", "variant").with_columns(pl.col(pl.Float64).round(3))
    )
    head = {k: v for k, v in summary.items() if k != "result"}
    with pl.Config(tbl_rows=60, tbl_cols=20, tbl_width_chars=200):
        return f"{json.dumps(head, indent=2)}\n\nBy family\n{fam}\n\nBy fold\n{folds}"


def load_features(settings: Settings, assumptions: Assumptions) -> pl.DataFrame:
    """The table `make features` wrote (DuckDB) or the warehouse table (BigQuery)."""
    if settings.engine == "bigquery":
        return make_engine(settings, assumptions).features()
    path = settings.data_dir / "features" / "features.parquet"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `make features` first")
    return pl.read_parquet(path)


def main() -> None:
    settings, assumptions = Settings(), load_assumptions()
    uri = settings.mlflow_tracking_uri
    features = load_features(settings, assumptions)
    print(report(train(features, assumptions, uri, artifact_location_for(uri))))


if __name__ == "__main__":
    main()
