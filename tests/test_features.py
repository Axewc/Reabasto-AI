from datetime import date, timedelta

import duckdb
import numpy as np
import polars as pl
import pytest
import sqlglot

from reabasto.config import load_assumptions
from reabasto.features.engine import BigQueryEngine, DuckDBEngine, make_engine
from reabasto.features.render import horizons_from_assumptions, render_sql
from reabasto.features.schema import FEATURE_COLUMNS, OUTPUT_COLUMNS, load_glossary

START = date(2016, 3, 1)
DAYS = 31  # March 2016; 2016-03-06 is a Sunday
HORIZONS = {0: 8, 1: 4}  # non-perishable 8 days, perishable 4 days
ITEM_DRY, ITEM_MILK = 100, 200
PROMO_DAYS = {date(2016, 3, 12), date(2016, 3, 13)}


def d(day: int) -> date:
    return date(2016, 3, day)


def sales_frame(scale_after: date | None = None) -> pl.DataFrame:
    """Store 1 (Quito) and store 2 (Guayaquil). unit_sales = day of month (x10 for milk)."""
    rows = []
    for i in range(DAYS):
        day = START + timedelta(days=i)
        factor = 10.0 if scale_after and day > scale_after else 1.0
        for store in (1, 2):
            rows.append((day, store, ITEM_DRY, float(day.day) * factor, day in PROMO_DAYS))
            rows.append((day, store, ITEM_MILK, 10.0 * day.day * factor, False))
    return pl.DataFrame(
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


ITEMS = pl.DataFrame(
    {"item_nbr": [ITEM_DRY, ITEM_MILK], "family": ["GROCERY I", "DAIRY"], "perishable": [0, 1]}
)
STORES = pl.DataFrame(
    {"store_nbr": [1, 2], "city": ["Quito", "Guayaquil"], "state": ["Pichincha", "Guayas"]}
)
HOLIDAYS = pl.DataFrame(
    [
        (d(10), "Holiday", "National", "Ecuador", False),
        (d(12), "Holiday", "National", "Ecuador", True),  # moved away: normal day
        (d(14), "Transfer", "National", "Ecuador", False),  # where it was moved to
        (d(20), "Holiday", "Local", "Quito", False),
        (d(21), "Holiday", "Local", "Guayaquil", False),
        (d(22), "Holiday", "Regional", "Pichincha", False),
        (d(23), "Bridge", "National", "Ecuador", False),
        (d(26), "Work Day", "National", "Ecuador", False),
        (d(27), "Event", "National", "Ecuador", False),
    ],
    schema={
        "date": pl.Date,
        "type": pl.String,
        "locale": pl.String,
        "locale_name": pl.String,
        "transferred": pl.Boolean,
    },
    orient="row",
)


def engine(sales: pl.DataFrame | None = None) -> DuckDBEngine:
    sources = {
        "sales_daily": sales if sales is not None else sales_frame(),
        "items": ITEMS,
        "stores": STORES,
        "holidays_events": HOLIDAYS,
    }
    return DuckDBEngine(sources, HORIZONS)


@pytest.fixture(scope="module")
def feats() -> pl.DataFrame:
    return engine().features()


def row(df: pl.DataFrame, day: date, store: int = 1, item: int = ITEM_DRY) -> dict:
    match = df.filter(
        (pl.col("date") == day) & (pl.col("store_nbr") == store) & (pl.col("item_nbr") == item)
    )
    assert match.height == 1
    return match.row(0, named=True)


def test_output_contract(feats):
    assert tuple(feats.columns) == OUTPUT_COLUMNS
    assert feats.height == DAYS * 4


def test_lags_use_same_weekday_as_first_horizon_day(feats):
    r = row(feats, d(29))
    assert (r["lag_7"], r["lag_14"], r["lag_28"]) == (23.0, 16.0, 2.0)
    assert row(feats, d(6))["lag_7"] is None  # needs day t-6 = Feb 29, before the series


def test_rolling_windows_end_at_t_and_need_a_full_window(feats):
    r = row(feats, d(29))
    assert r["ma_7"] == pytest.approx(np.mean(range(23, 30)))
    assert r["ma_28"] == pytest.approx(np.mean(range(2, 30)))
    assert r["std_28"] == pytest.approx(np.std(range(2, 30), ddof=1))
    assert row(feats, d(27))["ma_28"] is None
    assert row(feats, d(28))["ma_28"] == pytest.approx(np.mean(range(1, 29)))


def test_target_sums_next_h_days_and_is_null_past_data_end(feats):
    assert row(feats, d(10))["y_h"] == sum(range(11, 19))  # H = 8
    assert row(feats, d(10), item=ITEM_MILK)["y_h"] == 10 * sum(range(11, 15))  # H = 4
    assert row(feats, d(23))["y_h"] == sum(range(24, 32))
    assert row(feats, d(24))["y_h"] is None
    assert row(feats, d(27), item=ITEM_MILK)["y_h"] == 10 * sum(range(28, 32))
    assert row(feats, d(28), item=ITEM_MILK)["y_h"] is None


def test_horizon_comes_from_perishable_flag(feats):
    assert row(feats, d(5))["horizon_days"] == 8
    assert row(feats, d(5), item=ITEM_MILK)["horizon_days"] == 4


def test_promo_days_in_horizon(feats):
    assert row(feats, d(10))["promo_days_h"] == 2  # window 11..18
    assert row(feats, d(12))["promo_days_h"] == 1  # window 13..20
    assert row(feats, d(13))["promo_days_h"] == 0
    assert row(feats, d(10), item=ITEM_MILK)["promo_days_h"] == 0


def test_payday_days_count_15th_and_month_end(feats):
    assert row(feats, d(10))["payday_days_h"] == 1  # 11..18 has the 15th
    assert row(feats, d(16))["payday_days_h"] == 0  # 17..24
    assert row(feats, d(24))["payday_days_h"] == 1  # 25..Apr 1 has Mar 31, past data end


def test_holidays_honour_transfers_and_locale(feats):
    # Window 10..17 would include the 10th only if it started on the 9th.
    assert row(feats, d(9))["holiday_days_h"] == 2  # 10 (national) + 14 (transfer), not 12
    assert row(feats, d(11))["holiday_days_h"] == 1  # only the transfer on the 14th
    # Window 19..26: Quito gets local 20, regional 22 and bridge 23; Work Day 26 is not off
    assert row(feats, d(18), store=1)["holiday_days_h"] == 3
    # Guayaquil: its own local 21 and the national bridge 23
    assert row(feats, d(18), store=2)["holiday_days_h"] == 2
    assert row(feats, d(25))["holiday_days_h"] == 0  # 26..Apr 2: Work Day and Event only


def test_dayofweek_has_bigquery_semantics(feats):
    assert row(feats, d(6))["dow"] == 1  # Sunday
    assert row(feats, d(5))["dow"] == 7  # Saturday
    assert row(feats, d(7))["dow"] == 2  # Monday


def test_dayofweek_parity_on_known_dates():
    sql = "SELECT EXTRACT(DAYOFWEEK FROM DATE '2024-01-07') AS sun, " + (
        "EXTRACT(DAYOFWEEK FROM DATE '2024-01-13') AS sat"
    )
    duck = render_sql("duckdb", HORIZONS, sql=sql)
    assert duckdb.sql(duck).fetchone() == (1, 7)


def test_earthquake_flag():
    sales = sales_frame().with_columns(pl.col("date").dt.offset_by("45d"))  # Apr 15 .. May 15
    df = engine(sales).features()
    assert row(df, date(2016, 4, 15))["earthquake"] == 0
    assert row(df, date(2016, 4, 16))["earthquake"] == 1
    assert row(df, date(2016, 5, 15))["earthquake"] == 1


def test_no_leakage_future_sales_only_change_the_target(feats):
    cutoff = d(15)
    changed = engine(sales_frame(scale_after=cutoff)).features()
    upto = pl.col("date") <= cutoff
    before, after = feats.filter(upto), changed.filter(upto)
    assert before.select(FEATURE_COLUMNS).equals(after.select(FEATURE_COLUMNS))
    assert not before["y_h"].equals(after["y_h"])


def test_date_filter_keeps_history_before_start(feats):
    part = engine().features(start=d(29), end=d(30))
    assert part["date"].unique().sort().to_list() == [d(29), d(30)]
    full = feats.filter(pl.col("date").is_between(d(29), d(30)))
    assert part.equals(full)


def test_glossary_names_every_feature():
    glossary = load_glossary()
    assert set(FEATURE_COLUMNS) <= set(glossary)
    assert all(glossary[c].strip() for c in FEATURE_COLUMNS)


def test_horizons_come_from_assumptions():
    assert horizons_from_assumptions(load_assumptions()) == {0: 8, 1: 4}


class StubJob:
    def result(self):
        return self


class StubClient:
    def __init__(self):
        self.calls = []

    def query(self, sql, job_config=None):
        self.calls.append((sql, job_config))
        return StubJob()


def test_bigquery_sql_qualifies_sources_and_inlines_horizons():
    bq = BigQueryEngine("proj", "reabasto", HORIZONS, client=StubClient())
    sql = bq.sql()
    tree = sqlglot.parse_one(sql, read="bigquery")
    tables = {t.sql(dialect="bigquery") for t in tree.find_all(sqlglot.exp.Table)}
    for name in ("sales_daily", "items", "stores", "holidays_events"):
        assert any(t.startswith(f"proj.reabasto.{name}") for t in tables)
    assert "horizons" not in {t.name for t in tree.find_all(sqlglot.exp.Table)}
    assert "EXTRACT(DAYOFWEEK FROM" in sql  # untouched: BigQuery already has the semantics


def test_bigquery_materialize_uses_destination_table_not_dml():
    client = StubClient()
    BigQueryEngine("proj", "reabasto", HORIZONS, client=client).materialize()
    sql, config = client.calls[0]
    assert sql.lstrip().upper().startswith(("WITH", "/*"))
    assert "INSERT" not in sql.upper() and "CREATE TABLE" not in sql.upper()
    assert config.destination.table_id == "features"
    assert config.destination.dataset_id == "reabasto"
    assert config.write_disposition == "WRITE_TRUNCATE"
    assert config.time_partitioning.field == "date"


def test_make_engine_selects_by_setting(tmp_path):
    from reabasto.config import Settings

    a = load_assumptions()
    assert isinstance(make_engine(Settings(engine="duckdb", data_dir=tmp_path), a), DuckDBEngine)
    bq = make_engine(Settings(engine="bigquery", gcp_project="p"), a)
    assert isinstance(bq, BigQueryEngine)
    with pytest.raises(ValueError):
        make_engine(Settings(engine="spark"), a)
