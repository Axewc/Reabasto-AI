"""12-week simulation: model quantiles vs the MA28 baseline, compared at the same fill rate.

    python -m reabasto.policy.simulate [--forecasts PATH] [--out-dir DIR]

Reads `$DATA_DIR/clean/{sales,items}.parquet` and `$DATA_DIR/forecasts/sim_forecasts.parquet`
and writes `$DATA_DIR/results/{frontier.parquet,summary.json,frontier.png}`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from reabasto.config import Assumptions, Settings, load_assumptions
from reabasto.policy.baseline import MA_WINDOW, baseline_targets
from reabasto.policy.data import (
    SimInputs,
    check_forecasts,
    load_inputs,
    sweep_quantiles,
    target_matrix,
)
from reabasto.policy.engine import simulate
from reabasto.policy.frontier import compare_at_fill_rate
from reabasto.policy.metrics import TOTAL, policy_metrics

HEADLINE_QUANTILE = "q90"
MAX_K = 30


@dataclass(frozen=True)
class FrontierRun:
    frontier: pl.DataFrame
    summary: dict


def _run_policy(inputs: SimInputs, targets, rounding: str) -> list[dict]:
    result = simulate(inputs.demand, targets, inputs.lead_times, inputs.decimals, rounding)
    return policy_metrics(result, inputs.costs)


def _rows(policy: str, param: float, label: str, metrics: list[dict]) -> list[dict]:
    return [{"policy": policy, "param": float(param), "label": label, **m} for m in metrics]


def _fill(metrics: list[dict]) -> dict[str, float]:
    return {m["family"]: m["fill_rate"] for m in metrics}


def run_frontier(
    inputs: SimInputs, forecasts: pl.DataFrame, assumptions: Assumptions, max_k: int = MAX_K
) -> FrontierRun:
    """Sweep both policies, build the frontier and the same-fill-rate headline."""
    rounding = str(assumptions.simulation.get("rounding", "ceil"))
    quantiles = sweep_quantiles(forecasts)
    if HEADLINE_QUANTILE not in quantiles:
        raise ValueError(f"forecasts need a {HEADLINE_QUANTILE} column for the headline")

    rows: list[dict] = []
    filled: dict[str, int] = {}
    model_fill: dict[str, float] = {}
    for col in quantiles:
        targets, filled[col] = target_matrix(forecasts, inputs.keys, col, inputs.decision_days)
        metrics = _run_policy(inputs, targets, rounding)
        rows += _rows("model", int(col[1:]) / 100, col, metrics)
        for fam, f in _fill(metrics).items():
            model_fill[fam] = max(model_fill.get(fam, 0.0), f)

    # Extend k until the baseline reaches the model's best fill rate in every family.
    ks: list[int] = []
    for k in range(max_k + 1):
        metrics = _run_policy(
            inputs, baseline_targets(inputs.daily_ma, inputs.horizons, k), rounding
        )
        rows += _rows("baseline", k, f"k={k}", metrics)
        ks.append(k)
        if all(f >= model_fill[fam] for fam, f in _fill(metrics).items()):
            break

    frontier = pl.DataFrame(rows)
    summary = _summary(frontier, inputs, assumptions, quantiles, ks, filled)
    return FrontierRun(frontier, summary)


def compare_point(frontier: pl.DataFrame, label: str, family: str) -> dict:
    fam = frontier.filter(pl.col("family") == family)
    base = fam.filter(pl.col("policy") == "baseline")
    point = fam.filter((pl.col("policy") == "model") & (pl.col("label") == label)).row(
        0, named=True
    )
    return compare_at_fill_rate(
        base["fill_rate"].to_list(),
        base["avg_inventory_mxn"].to_list(),
        point["fill_rate"],
        point["avg_inventory_mxn"],
    ).to_dict()


def _summary(
    frontier: pl.DataFrame,
    inputs: SimInputs,
    assumptions: Assumptions,
    quantiles: list[str],
    ks: list[int],
    filled: dict[str, int],
) -> dict:
    families = sorted(set(frontier["family"].to_list()) - {TOTAL})
    by_family = {f: compare_point(frontier, HEADLINE_QUANTILE, f) for f in families}
    total = compare_point(frontier, HEADLINE_QUANTILE, TOTAL)
    others = {q: {f: compare_point(frontier, q, f) for f in [TOTAL, *families]} for q in quantiles}
    return {
        "headline": total["texto"],
        "comparison_point": HEADLINE_QUANTILE,
        "total": total,
        "by_family": by_family,
        "all_model_points": others,
        "model_quantiles": quantiles,
        "baseline_k": ks,
        "sim_start": inputs.days[0].isoformat(),
        "sim_end": inputs.days[-1].isoformat(),
        "n_days": len(inputs.days),
        "n_series": inputs.keys.height,
        "series_per_family": dict(inputs.keys.group_by("family").len().sort("family").iter_rows()),
        "forecast_cells_filled": filled,
        "assumptions": {
            "horizon": assumptions.horizon,
            "service_level": assumptions.service_level,
            "families": {k: v.model_dump() for k, v in assumptions.families.items()},
            "simulation": assumptions.simulation,
            "baseline": f"S = MA{MA_WINDOW} × (H + k), k = {ks[0]}..{ks[-1]}",
            "initial_inventory": "S de cada política al cierre de sim_start − 1, sin tránsito",
            "demand": "venta histórica del tramo (demanda censurada: sin existencia no hay venta)",
        },
    }


def write_outputs(run: FrontierRun, out_dir: Path) -> dict[str, Path]:
    from reabasto.policy.plot import plot_frontier

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "frontier": out_dir / "frontier.parquet",
        "summary": out_dir / "summary.json",
        "plot": out_dir / "frontier.png",
    }
    run.frontier.write_parquet(paths["frontier"])
    paths["summary"].write_text(json.dumps(run.summary, indent=2, ensure_ascii=False))
    comparisons = {TOTAL: run.summary["total"], **run.summary["by_family"]}
    plot_frontier(run.frontier, comparisons, paths["plot"], run.summary["comparison_point"])
    return paths


def main(argv: list[str] | None = None) -> int:
    settings = Settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    parser.add_argument("--forecasts", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    data_dir: Path = args.data_dir
    forecasts_path = args.forecasts or data_dir / "forecasts" / "sim_forecasts.parquet"
    if not forecasts_path.exists():
        print(
            f"No existe {forecasts_path}. Genera primero los pronósticos de simulación "
            "(bloque 3, modelo) o pasa --forecasts RUTA.",
            file=sys.stderr,
        )
        return 2

    started = time.perf_counter()
    assumptions = load_assumptions()
    forecasts = pl.read_parquet(forecasts_path)
    sales = pl.read_parquet(data_dir / "clean" / "sales.parquet")
    items = pl.read_parquet(data_dir / "clean" / "items.parquet")
    inputs = load_inputs(sales, items, assumptions, only=forecasts)
    check_forecasts(forecasts, inputs.keys)
    run = run_frontier(inputs, forecasts, assumptions)
    paths = write_outputs(run, args.out_dir or data_dir / "results")

    print(run.summary["headline"])
    for fam, comp in run.summary["by_family"].items():
        print(f"  {fam}: {comp['texto']}")
    print(f"{len(run.frontier)} filas, {time.perf_counter() - started:.1f}s")
    for path in paths.values():
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
