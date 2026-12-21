import csv
import io
import sqlite3

from api_support import ANA, DAY, FakeForecaster, forecast, proposal_id

from reabasto.api.services.orders import format_quantity, po_number


def decide(client, pid, **body):
    assert client.post(f"/proposals/{pid}/decision", json=body, headers=ANA).status_code == 200


def export(client, day=DAY):
    return client.get("/orders/export", params={"fecha": day.isoformat()}, headers=ANA)


def test_orders_export_lines_and_arrival_dates(make_app, tmp_path, settings):
    client = make_app(
        forecaster=FakeForecaster(
            {
                DAY: [
                    forecast(1, 100, p50=10.0, p90=12.0),  # PC, L=7
                    forecast(1, 200, p50=2.0, p90=3.25),  # KG, L=3
                    forecast(2, 100, p50=10.0, p90=20.0),  # rejected
                    forecast(2, 200, p50=1.0, p90=2.0),  # adjusted to 0 -> no line
                ]
            }
        )
    )
    client.post("/plan/run", json={"fecha": DAY.isoformat()}, headers=ANA)
    decide(client, proposal_id(client, 1, 100), action="approve")
    decide(client, proposal_id(client, 1, 200), action="adjust", cantidad=2.5, comentario="ok")
    decide(client, proposal_id(client, 2, 100), action="reject", comentario="no")
    decide(client, proposal_id(client, 2, 200), action="adjust", cantidad=0, comentario="no")

    r = export(client)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    assert r.headers["x-order-lines"] == "2"
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert list(rows[0]) == ["EBELN", "EBELP", "MATNR", "WERKS", "MENGE", "MEINS", "EINDT"]
    assert rows == [
        # decided end of 2017-05-24: L=7 -> start of 2017-06-01; L=3 -> start of 2017-05-28
        {"EBELN": "4517052401", "EBELP": "00010", "MATNR": "100", "WERKS": "1",
         "MENGE": "12", "MEINS": "PC", "EINDT": "20170601"},
        {"EBELN": "4517052401", "EBELP": "00020", "MATNR": "200", "WERKS": "1",
         "MENGE": "2.5", "MEINS": "KG", "EINDT": "20170528"},
    ]  # fmt: skip

    written = tmp_path / "outbox" / "orders_20170524.csv"
    assert written.read_text() == r.text

    conn = sqlite3.connect(settings.sqlite_path)
    [(user, detail)] = conn.execute(
        "SELECT user, detail FROM audit_log WHERE action = 'orders.export'"
    ).fetchall()
    assert user == "ana" and '"lines": 2' in detail


def test_export_without_orders_is_just_the_header(client, tmp_path):
    r = export(client)
    assert r.status_code == 200
    assert r.text == "EBELN,EBELP,MATNR,WERKS,MENGE,MEINS,EINDT\n"
    assert (tmp_path / "outbox" / "orders_20170524.csv").exists()


def test_export_requires_a_date(client):
    assert client.get("/orders/export", headers=ANA).status_code == 422


def test_order_number_and_quantity_formatting():
    assert po_number(DAY, 3) == "4517052403"
    assert format_quantity(12.0, "PC") == "12"
    assert format_quantity(2.0, "KG") == "2.0"
