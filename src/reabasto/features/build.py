"""`make features`: materialise the feature table with the configured engine.

DuckDB writes $DATA_DIR/features/features.parquet; BigQuery writes `<dataset>.features`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import polars as pl

from reabasto.config import Settings, load_assumptions
from reabasto.features.engine import BigQueryEngine, make_engine
from reabasto.features.schema import TARGET


def summarize(df: pl.DataFrame, seconds: float) -> dict:
    return {
        "rows": df.height,
        "series": df.select(pl.struct("store_nbr", "item_nbr").n_unique()).item(),
        "first_date": str(df["date"].min()),
        "last_date": str(df["date"].max()),
        "null_target_rows": int(df[TARGET].null_count()),
        "runtime_s": round(seconds, 2),
    }


def build_features(settings: Settings) -> dict:
    engine = make_engine(settings, load_assumptions())
    start = time.perf_counter()
    if isinstance(engine, BigQueryEngine):
        result = engine.materialize()
        return {"table": engine.table_id("features"), "rows": result.total_rows}
    df = engine.features()
    out: Path = settings.data_dir / "features" / "features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out, compression="zstd")
    return {"path": str(out), **summarize(df, time.perf_counter() - start)}


def main() -> None:
    print(json.dumps(build_features(Settings()), indent=2))


if __name__ == "__main__":
    main()
