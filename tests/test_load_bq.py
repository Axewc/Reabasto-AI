from reabasto.config import Settings
from reabasto.ingest.load_bq import load_all, load_job_config


class StubJob:
    output_rows = 3

    def result(self):
        return self


class StubClient:
    def __init__(self):
        self.calls = []

    def load_table_from_file(self, fh, table_id, job_config=None):
        self.calls.append((fh.read(), table_id, job_config))
        return StubJob()


def test_sales_load_is_partitioned_by_date_and_replaces_the_table():
    config = load_job_config("PARQUET", partition_field="date")
    assert config.source_format == "PARQUET"
    assert config.write_disposition == "WRITE_TRUNCATE"
    assert config.time_partitioning.field == "date"


def test_load_all_sends_every_table_through_a_load_job(tmp_path):
    for rel in ("clean/sales.parquet", "clean/items.parquet", "clean/stores.parquet"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(b"PAR1")
    (tmp_path / "csv").mkdir()
    (tmp_path / "csv/holidays_events.csv").write_text("date,type\n")
    client = StubClient()
    settings = Settings(data_dir=tmp_path, gcp_project="proj", bq_dataset="reabasto")

    loaded = load_all(settings, client=client)

    assert loaded == {"sales_daily": 3, "items": 3, "stores": 3, "holidays_events": 3}
    by_table = {table_id: config for _, table_id, config in client.calls}
    assert by_table["proj.reabasto.sales_daily"].time_partitioning.field == "date"
    assert by_table["proj.reabasto.items"].time_partitioning is None
    assert by_table["proj.reabasto.holidays_events"].source_format == "CSV"
