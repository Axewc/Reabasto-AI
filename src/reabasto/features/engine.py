"""Where features.sql runs: DuckDB over local files, or BigQuery over the warehouse."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import duckdb
import polars as pl

from reabasto.config import Assumptions, Settings
from reabasto.features.render import horizons_from_assumptions, render_sql
from reabasto.features.schema import SOURCE_TABLES, normalize

Source = str | Path | pl.DataFrame


class FeatureEngine(Protocol):
    def features(self, start: date | None = None, end: date | None = None) -> pl.DataFrame:
        """Feature rows for origins in [start, end] (all origins when both are None)."""
        ...


def default_sources(data_dir: Path) -> dict[str, Path]:
    return {
        "sales_daily": data_dir / "clean" / "sales.parquet",
        "items": data_dir / "clean" / "items.parquet",
        "stores": data_dir / "clean" / "stores.parquet",
        "holidays_events": data_dir / "csv" / "holidays_events.csv",
    }


def _register(con: duckdb.DuckDBPyConnection, name: str, source: Source) -> None:
    if isinstance(source, pl.DataFrame):
        con.register(name, source.to_arrow())
        return
    path = str(source).replace("'", "''")
    reader = "read_csv_auto" if str(source).endswith(".csv") else "read_parquet"
    con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM {reader}('{path}')")


class DuckDBEngine:
    """Transpiles the BigQuery SQL and runs it in-process over Parquet/CSV or DataFrames."""

    def __init__(self, sources: Mapping[str, Source], horizons: Mapping[int, int]):
        missing = set(SOURCE_TABLES) - set(sources)
        if missing:
            raise ValueError(f"Missing sources: {sorted(missing)}")
        self.sources = dict(sources)
        self.horizons = dict(horizons)

    def sql(self, start: date | None = None, end: date | None = None) -> str:
        return render_sql("duckdb", self.horizons, start=start, end=end)

    def features(self, start: date | None = None, end: date | None = None) -> pl.DataFrame:
        con = duckdb.connect()
        try:
            for name, source in self.sources.items():
                _register(con, name, source)
            table = con.execute(self.sql(start, end)).to_arrow_table()
        finally:
            con.close()
        return normalize(pl.from_arrow(table))


class BigQueryEngine:
    """Runs the SQL as a BigQuery query job. The client is injected (or built lazily with
    Application Default Credentials), so nothing here touches the network at import."""

    def __init__(
        self,
        project: str,
        dataset: str,
        horizons: Mapping[int, int],
        client: Any | None = None,
    ):
        self.project = project
        self.dataset = dataset
        self.horizons = dict(horizons)
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            from google.cloud import bigquery

            self._client = bigquery.Client(project=self.project or None)
        return self._client

    def table_id(self, name: str) -> str:
        return f"{self.project}.{self.dataset}.{name}"

    def sql(self, start: date | None = None, end: date | None = None) -> str:
        table_map = {name: self.table_id(name) for name in SOURCE_TABLES}
        return render_sql("bigquery", self.horizons, table_map=table_map, start=start, end=end)

    def materialize_job_config(self, destination: str = "features") -> Any:
        from google.cloud import bigquery

        return bigquery.QueryJobConfig(
            destination=self.table_id(destination),
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
            time_partitioning=bigquery.TimePartitioning(field="date"),
            clustering_fields=["store_nbr", "item_nbr"],
        )

    def materialize(self, destination: str = "features") -> Any:
        """Write the full feature table with a query job + destination table (no DML)."""
        job = self.client.query(self.sql(), job_config=self.materialize_job_config(destination))
        return job.result()

    def features(self, start: date | None = None, end: date | None = None) -> pl.DataFrame:
        job = self.client.query(self.sql(start, end))
        return normalize(pl.from_arrow(job.result().to_arrow()))


def make_engine(settings: Settings, assumptions: Assumptions) -> FeatureEngine:
    horizons = horizons_from_assumptions(assumptions)
    if settings.engine == "duckdb":
        return DuckDBEngine(default_sources(settings.data_dir), horizons)
    if settings.engine == "bigquery":
        return BigQueryEngine(settings.gcp_project, settings.bq_dataset, horizons)
    raise ValueError(f"Unknown ENGINE: {settings.engine}")
