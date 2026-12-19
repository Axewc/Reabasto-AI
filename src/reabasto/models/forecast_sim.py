"""`make forecast-sim`: frozen-model forecasts for every origin of the simulation.

Origins run from sim_start - 1 (the policy sets the initial inventory there) to sim_end.
Features at origin t use sales up to t only; the models were fitted on targets ending by
valid_end and are loaded from the registry by alias.
"""

from __future__ import annotations

import argparse
import json
from datetime import timedelta

from reabasto.config import Settings, load_assumptions
from reabasto.domain import FORECAST_REQUIRED
from reabasto.features.engine import make_engine
from reabasto.models.forecaster import calibrated_frame
from reabasto.models.quantile import QUANTILES
from reabasto.models.registry import CHAMPION, connect, load_registered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alias", default=CHAMPION)
    parser.add_argument(
        "--fallback-to-latest",
        action="store_true",
        help="use the latest registered version when the alias is not set",
    )
    args = parser.parse_args()

    settings, assumptions = Settings(), load_assumptions()
    split = assumptions.split
    client = connect(settings.mlflow_tracking_uri)
    loaded = load_registered(client, QUANTILES, args.alias, args.fallback_to_latest)

    start = split.sim_start - timedelta(days=1)
    features = make_engine(settings, assumptions).features(start=start, end=split.sim_end)
    frame = calibrated_frame(features, loaded).sort("date", "store_nbr", "item_nbr")
    missing = set(FORECAST_REQUIRED) - set(frame.columns)
    if missing:
        raise RuntimeError(f"forecast contract broken, missing {sorted(missing)}")

    out = settings.data_dir / "forecasts" / "sim_forecasts.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(out)
    meta = {
        "path": str(out),
        "rows": frame.height,
        "columns": frame.columns,
        "first_origin": str(frame["date"].min()),
        "last_origin": str(frame["date"].max()),
        "origins": frame["date"].n_unique(),
        "series": frame.select("store_nbr", "item_nbr").unique().height,
        "model_version": loaded.version,
        "calibration_factors": {str(a): f for a, f in sorted(loaded.factors.items())},
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
