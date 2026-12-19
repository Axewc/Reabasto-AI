"""Column contract of the feature table (written by features.sql, read by the models)."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import yaml

KEYS = ("date", "store_nbr", "item_nbr")
TARGET = "y_h"

# Model inputs, in the order the models were trained with (the MLflow signature).
FEATURE_COLUMNS = (
    "lag_7",
    "lag_14",
    "lag_28",
    "ma_7",
    "ma_28",
    "std_28",
    "dow",
    "perishable",
    "horizon_days",
    "promo_days_h",
    "holiday_days_h",
    "payday_days_h",
    "earthquake",
)

OUTPUT_COLUMNS = (*KEYS, "family", *FEATURE_COLUMNS, TARGET)

SOURCE_TABLES = ("sales_daily", "items", "stores", "holidays_events")

GLOSSARY_PATH = Path(__file__).with_name("glossary.yaml")


def normalize(df: pl.DataFrame) -> pl.DataFrame:
    """Same dtypes whichever engine produced the frame (DuckDB and BigQuery differ)."""
    return (
        df.select(OUTPUT_COLUMNS)
        .with_columns(
            pl.col("date").cast(pl.Date),
            pl.col("store_nbr").cast(pl.Int16),
            pl.col("item_nbr").cast(pl.Int32),
            pl.col("family").cast(pl.String),
            *(pl.col(c).cast(pl.Float64) for c in (*FEATURE_COLUMNS, TARGET)),
        )
        .sort(*KEYS[1:], KEYS[0])
    )


def load_glossary(path: Path = GLOSSARY_PATH) -> dict[str, str]:
    """feature -> Spanish business name."""
    return {str(k): str(v) for k, v in yaml.safe_load(path.read_text()).items()}
