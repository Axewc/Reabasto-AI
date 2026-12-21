"""Bounded explanation batches in /plan/run, plus on-demand explanation."""

import sqlite3

from api_support import ANA, BETO, DAY, proposal_id, upload, valid_export


def plan(client, **body):
    upload(client, valid_export(), "ventas_2017-05-24.csv")
    return client.post("/plan/run", json={"fecha": DAY.isoformat(), **body}, headers=ANA).json()


def explained_keys(client):
    rows = client.get("/proposals", params={"fecha": DAY.isoformat()}, headers=ANA).json()
    return {(r["tienda"], r["sku"]) for r in rows if r["explanation"]}


def test_plan_run_explains_a_bounded_batch_riskiest_first(client, explainer):
    body = plan(client, explain_limit=1)
    assert body["explained"] == 1
    assert body["explanations_pending"] == body["with_order"] - 1
    assert len(explainer.calls) == 1
    first = explainer.calls[0]
    risks = {"alto": 0, "medio": 1, "bajo": 2}
    # nothing riskier than the one explained was left behind
    rows = client.get("/proposals", params={"fecha": DAY.isoformat()}, headers=ANA).json()
    pending = [r["proposal"] for r in rows if r["cantidad"] > 0 and not r["explanation"]]
    assert all(risks[p["nivel_riesgo"]] >= risks[first.nivel_riesgo] for p in pending)


def test_zero_limit_explains_nothing_and_batch_endpoint_continues(client, explainer):
    body = plan(client, explain_limit=0)
    assert body["explained"] == 0 and body["explanations_pending"] == body["with_order"]
    batch = client.post(
        "/plan/explain", json={"fecha": DAY.isoformat(), "limit": None}, headers=ANA
    ).json()
    assert batch["explained"] == body["with_order"] and batch["remaining"] == 0
    again = client.post("/plan/explain", json={"fecha": DAY.isoformat()}, headers=ANA).json()
    assert again["explained"] == 0 and again["already_explained"] == body["with_order"]


def test_explain_one_on_demand_and_rejects_zero_quantity(client, explainer):
    plan(client, explain_limit=0)
    pid = proposal_id(client, 1, 100)
    out = client.post(f"/proposals/{pid}/explain", headers=ANA)
    assert out.status_code == 200 and out.json()["explanation"]["status"] == "ok"
    assert explained_keys(client) == {(1, 100)}
    zero = proposal_id(client, 1, 200)
    assert client.post(f"/proposals/{zero}/explain", headers=ANA).status_code == 422
    assert client.post("/proposals/9999/explain", headers=ANA).status_code == 404


def test_changed_proposal_loses_its_stale_explanation(client, forecaster):
    plan(client)
    assert (1, 100) in explained_keys(client)
    forecaster.by_day[DAY][0] = forecaster.by_day[DAY][0].model_copy(update={"p90": 80.0})
    body = client.post(
        "/plan/run", json={"fecha": DAY.isoformat(), "explain_limit": 0}, headers=ANA
    ).json()
    assert (1, 100) not in explained_keys(client)
    assert body["explanations_pending"] >= 1


def test_batch_explanations_are_audited_once_per_batch_with_their_user(client, settings):
    body = plan(client, explain_limit=0)
    client.post("/plan/explain", json={"fecha": DAY.isoformat(), "limit": 1}, headers=BETO)
    client.post("/plan/explain", json={"fecha": DAY.isoformat(), "limit": 0}, headers=BETO)
    conn = sqlite3.connect(settings.sqlite_path)
    rows = conn.execute(
        "SELECT user, entity_id, detail FROM audit_log WHERE action = 'plan.explain'"
    ).fetchall()
    # the zero-limit plan run and the empty batch explained nothing: no rows for them
    remaining = body["with_order"] - 1
    assert rows == [("beto", DAY.isoformat(), f'{{"explained": 1, "remaining": {remaining}}}')]
