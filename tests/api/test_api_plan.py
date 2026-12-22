import sqlite3

from api_support import ANA, DAY, FakeForecaster, forecast, proposal_id, upload, valid_export


def run(client, day=DAY):
    return client.post("/plan/run", json={"fecha": day.isoformat()}, headers=ANA)


def proposals(client, **params):
    return client.get("/proposals", params={"fecha": DAY.isoformat(), **params}, headers=ANA).json()


def by_key(rows):
    return {(p["tienda"], p["sku"]): p for p in rows}


def test_plan_uses_stock_from_the_accepted_load(planned, explainer):
    rows = by_key(proposals(planned))
    assert set(rows) == {(1, 100), (1, 200), (2, 100), (2, 200)}
    p = rows[(1, 100)]["proposal"]
    assert p["existencia"] > 0 and p["en_transito"] == 0
    assert p["familia"] == "GROCERY I" and p["uom"] == "PC" and p["lead_time_dias"] == 7
    assert rows[(1, 200)]["proposal"]["lead_time_dias"] == 3
    assert {(r["status"], r["modelo_version"]) for r in rows.values()} == {
        ("pending", "fake-model-1")
    }


def test_only_proposals_with_an_order_are_explained(planned, explainer, settings):
    rows = by_key(proposals(planned))
    ordered = {k for k, r in rows.items() if r["cantidad"] > 0}
    assert (1, 100) in ordered and (1, 200) not in ordered  # fixture guarantees both cases
    assert {(p.tienda, p.sku) for p in explainer.calls} == ordered
    for key, row in rows.items():
        if key in ordered:
            assert row["explanation"]["status"] == "ok"
            assert row["explanation"]["explicacion"]["nivel_riesgo"] == "bajo"
        else:
            assert row["explanation"] is None

    conn = sqlite3.connect(settings.sqlite_path)
    stored = conn.execute("SELECT COUNT(*), SUM(attempt = 1) FROM llm_calls").fetchone()
    assert stored == (len(ordered), len(ordered))


def test_plan_run_response_counts(client):
    upload(client, valid_export(), "ventas_2017-05-24.csv")
    body = run(client).json()
    assert body["fecha"] == "2017-05-24" and body["modelo_version"] == "fake-model-1"
    assert body["forecasts"] == 4 and body["proposals_written"] == 4
    assert body["explained"] == body["with_order"] >= 2
    assert body["kept_decided"] == 0 and body["removed_stale"] == 0


def test_rerun_keeps_decided_and_reuses_unchanged_explanations(planned, explainer, forecaster):
    approved = proposal_id(planned, 1, 100)
    before = planned.get(f"/proposals/{approved}", headers=ANA).json()
    assert (
        planned.post(
            f"/proposals/{approved}/decision", json={"action": "approve"}, headers=ANA
        ).status_code
        == 200
    )
    explained_first = len(explainer.calls)

    body = run(planned).json()
    assert body["kept_decided"] == 1 and body["proposals_written"] == 3
    assert body["explained"] == 0 and body["explanations_reused"] == body["with_order"]
    assert len(explainer.calls) == explained_first  # same numbers: no new LLM calls

    after = planned.get(f"/proposals/{approved}", headers=ANA).json()
    assert after["status"] == "approved" and after["proposal"] == before["proposal"]


def test_rerun_overwrites_pending_in_place_and_drops_stale(planned, forecaster, explainer):
    ids = {k: proposal_id(planned, *k) for k in [(1, 100), (2, 100), (2, 200)]}
    forecaster.by_day[DAY] = [
        forecast(1, 100, p50=60.0, p90=90.0),  # bigger forecast -> new quantity, re-explained
        forecast(2, 100, p50=10.0, p90=30.0),  # unchanged
        forecast(9, 999, p50=1.0, p90=2.0),  # unknown item: skipped, not an error
    ]
    calls_before = len(explainer.calls)
    body = run(planned).json()
    assert body["removed_stale"] == 2 and body["skipped_unknown_items"] == 1
    assert body["explained"] == 1 and len(explainer.calls) == calls_before + 1

    rows = by_key(proposals(planned))
    assert set(rows) == {(1, 100), (2, 100)}
    assert rows[(1, 100)]["id"] == ids[(1, 100)]  # same row, new numbers
    assert rows[(1, 100)]["proposal"]["p90"] == 90.0
    assert rows[(2, 100)]["id"] == ids[(2, 100)]


def test_plan_writes_an_audit_entry(planned, settings):
    conn = sqlite3.connect(settings.sqlite_path)
    actions = [r[0] for r in conn.execute("SELECT action FROM audit_log ORDER BY id")]
    assert actions == ["load.ingest", "plan.run", "plan.explain"]


def test_plan_without_stock_starts_from_zero(make_app):
    client = make_app(forecaster=FakeForecaster({DAY: [forecast(1, 100, p50=5.0, p90=8.0)]}))
    assert run(client).status_code == 200
    [row] = proposals(client)
    assert row["proposal"]["existencia"] == 0 and row["cantidad"] == 8.0


def test_custom_inventory_source_can_be_injected(make_app):
    class FixedInventory:
        def snapshot(self, day):
            return {(1, 100): (3.0, 2.0)}

    client = make_app(
        forecaster=FakeForecaster({DAY: [forecast(1, 100, p50=5.0, p90=8.0)]}),
        inventory_factory=lambda conn, master: FixedInventory(),
    )
    run(client)
    [row] = proposals(client)
    assert row["proposal"]["posicion"] == 5.0 and row["cantidad"] == 3.0
