import sqlite3

import polars as pl
from api_support import ANA, BETO, DAY, broken_export, upload, valid_export


def db(settings) -> sqlite3.Connection:
    conn = sqlite3.connect(settings.sqlite_path)
    conn.row_factory = sqlite3.Row
    return conn


def test_accepted_load_stores_stock_parquet_and_audit(client, settings):
    r = upload(client, valid_export(), "ventas_2017-05-24.csv")
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "accepted" and body["accepted"] is True
    assert body["duplicate"] is False
    assert body["fecha"] == "2017-05-24"
    assert body["rows"] == 4 and body["score"] == 1.0 and body["reasons"] == []
    assert body["user"] == "ana"

    conn = db(settings)
    stock = conn.execute("SELECT * FROM stock ORDER BY store_nbr, item_nbr").fetchall()
    keys = [(s["store_nbr"], s["item_nbr"]) for s in stock]
    assert keys == [(1, 100), (1, 200), (2, 100), (2, 200)]
    assert all(s["load_id"] == body["id"] and s["fecha"] == "2017-05-24" for s in stock)

    parquet = settings.data_dir / "ingested" / "ventas_2017-05-24.parquet"
    kept = pl.read_parquet(parquet)
    assert kept.height == 4
    assert kept.schema["FKDAT"] == pl.Date and kept.schema["LABST"] == pl.Float64

    audit = conn.execute("SELECT * FROM audit_log").fetchall()
    assert [(a["user"], a["action"], a["entity_id"]) for a in audit] == [
        ("ana", "load.ingest", str(body["id"]))
    ]


def test_same_bytes_twice_return_the_stored_result(client, settings):
    first = upload(client, valid_export(), "ventas_2017-05-24.csv").json()
    again = upload(client, valid_export(), "otro_nombre.csv", headers=BETO)
    assert again.status_code == 200
    body = again.json()
    assert body["duplicate"] is True
    assert body["id"] == first["id"] and body["sha256"] == first["sha256"]
    assert body["user"] == "ana"  # the original receiver, not the retrying client

    conn = db(settings)
    assert conn.execute("SELECT COUNT(*) FROM loads").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM stock").fetchone()[0] == 4
    assert conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0] == 1


def test_rejected_load_keeps_reasons_and_no_stock(client, settings):
    r = upload(client, broken_export(), "ventas_2017-05-24.csv")
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "rejected" and body["accepted"] is False
    assert body["score"] < 1.0
    failed = {reason.split(":")[0] for reason in body["reasons"]}
    assert {"Q04", "Q06", "Q07", "Q08"} <= failed
    report = {rule["rule_id"]: rule for rule in body["report"]}
    assert report["Q08"]["passed"] is False and report["Q02"]["passed"] is True

    conn = db(settings)
    assert conn.execute("SELECT COUNT(*) FROM stock").fetchone()[0] == 0
    assert not (settings.data_dir / "ingested").exists()


def test_file_date_must_match_filename_date(client):
    body = upload(client, valid_export(), "ventas_2017-05-25.csv").json()
    assert body["status"] == "rejected"
    assert body["fecha"] == "2017-05-25"
    assert any(r.startswith("Q05") for r in body["reasons"])


def test_date_comes_from_rows_when_filename_has_none(client):
    body = upload(client, valid_export(), "export.csv").json()
    assert body["status"] == "accepted" and body["fecha"] == DAY.isoformat()


def test_unreadable_file_is_rejected_not_an_error(client):
    body = upload(client, b"", "ventas_2017-05-24.csv").json()
    assert body["status"] == "rejected" and body["rows"] == 0
    assert body["reasons"][0].startswith("Q01")


def test_loads_history_lists_newest_first(client):
    upload(client, valid_export(), "ventas_2017-05-24.csv")
    upload(client, broken_export(), "ventas_2017-05-24_bad.csv")
    loads = client.get("/loads", headers=ANA).json()
    assert [load["status"] for load in loads] == ["rejected", "accepted"]
    assert client.get("/loads", params={"limit": 1}, headers=ANA).json()[0]["status"] == "rejected"
