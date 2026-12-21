"""Load the clean Parquet (and the small dimension tables) into BigQuery with load jobs.

Load jobs are free and atomic, and the BigQuery sandbox has no DML, so tables are
replaced (WRITE_TRUNCATE) rather than updated. `sales_daily` is partitioned by date so
queries that filter on date only scan the partitions they need.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from reabasto.config import Settings


def load_job_config(source_format: str, partition_field: str | None = None) -> Any:
    from google.cloud import bigquery

    config = bigquery.LoadJobConfig(
        source_format=source_format,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    if source_format == bigquery.SourceFormat.CSV:
        config.skip_leading_rows = 1
        config.autodetect = True
    if partition_field:
        config.time_partitioning = bigquery.TimePartitioning(field=partition_field)
    return config


def load_file(
    client: Any, path: Path, table_id: str, source_format: str, partition_field: str | None = None
) -> Any:
    with path.open("rb") as fh:
        job = client.load_table_from_file(
            fh, table_id, job_config=load_job_config(source_format, partition_field)
        )
    return job.result()


def load_all(settings: Settings, client: Any | None = None) -> dict[str, int]:
    """Replace sales_daily, items, stores and holidays_events in `<project>.<dataset>`."""
    from google.cloud import bigquery

    client = client or bigquery.Client(project=settings.gcp_project or None)
    data = settings.data_dir
    prefix = f"{settings.gcp_project}.{settings.bq_dataset}"
    parquet, csv = bigquery.SourceFormat.PARQUET, bigquery.SourceFormat.CSV
    plan = [
        ("sales_daily", data / "clean" / "sales.parquet", parquet, "date"),
        ("items", data / "clean" / "items.parquet", parquet, None),
        ("stores", data / "clean" / "stores.parquet", parquet, None),
        ("holidays_events", data / "csv" / "holidays_events.csv", csv, None),
    ]
    loaded = {}
    for name, path, fmt, partition in plan:
        result = load_file(client, path, f"{prefix}.{name}", fmt, partition)
        loaded[name] = getattr(result, "output_rows", None)
    return loaded


if __name__ == "__main__":
    print(json.dumps(load_all(Settings()), indent=2))
