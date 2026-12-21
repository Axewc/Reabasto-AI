import json
from datetime import UTC, datetime

import polars as pl
from api_support import ANA, DAY, FakeExplainer, FakeForecaster, forecast

from reabasto.api.services.reports import aggregate_llm_stats
from reabasto.store.records import StoredLLMCall


def call(attempt, model="m1", ok=True, latency=1.0, error=None, tokens=(10, 5)):
    return StoredLLMCall(
        id=attempt,
        proposal_id=1,
        created_at=datetime(2017, 5, 24, tzinfo=UTC),
        attempt=attempt,
        model=model,
        prompt_version="v1",
        latency_s=latency,
        tokens_in=tokens[0],
        tokens_out=tokens[1],
        error=error,
        guardrail_ok=None if error else ok,
    )


def test_llm_stats_aggregation():
    statuses = ["ok", "ok", "retried", "fallback"]
    calls = [
        call(1, latency=1.0),
        call(1, latency=2.0),
        call(1, ok=False, latency=3.0),
        call(2, ok=True, latency=4.0),
        call(1, model="m2", error="timeout", latency=10.0, tokens=(0, 0)),
        call(2, model="m2", ok=False, latency=5.0),
    ]
    stats = aggregate_llm_stats(statuses, calls)
    assert (stats.explanations, stats.ok, stats.retried, stats.fallback) == (4, 2, 1, 1)
    assert stats.retry_rate == 0.25 and stats.fallback_rate == 0.25
    assert stats.calls == 6
    assert stats.first_pass_guardrail_rate == 0.5  # 2 of 4 first attempts passed
    assert stats.format_error_rate == 0.0  # "timeout" is a transport failure
    assert stats.transport_error_rate == round(1 / 6, 4)
    assert stats.latency.mean_s == round(25 / 6, 4)
    assert stats.latency.p50_s == 3.0 and stats.latency.p95_s == 10.0
    by_model = {m.model: m for m in stats.by_model}
    assert by_model["m1"].calls == 4 and by_model["m1"].tokens_in == 40
    assert by_model["m2"].tokens_out == 5 and by_model["m2"].mean_latency_s == 7.5


def test_llm_stats_empty():
    stats = aggregate_llm_stats([], [])
    assert stats.explanations == 0 and stats.first_pass_guardrail_rate is None
    assert stats.latency.mean_s is None and stats.by_model == []


def test_llm_stats_endpoint(make_app):
    client = make_app(
        forecaster=FakeForecaster({DAY: [forecast(1, 100, 5, 8), forecast(2, 100, 5, 8),
                                         forecast(1, 200, 5, 8)]}),
        explainer=FakeExplainer(statuses=("ok", "retried", "fallback")),
    )  # fmt: skip
    client.post("/plan/run", json={"fecha": DAY.isoformat()}, headers=ANA)
    body = client.get("/llm/stats", headers=ANA).json()
    assert (body["ok"], body["retried"], body["fallback"]) == (1, 1, 1)
    assert body["calls"] == 5
    assert body["first_pass_guardrail_rate"] == round(1 / 3, 4)
    assert body["by_model"][0]["model"] == "fake-llm"
    other_day = client.get("/llm/stats", params={"fecha": "2017-05-25"}, headers=ANA).json()
    assert other_day["explanations"] == 0


def test_impact_404_until_simulation_results_exist(client, settings):
    r = client.get("/impact", headers=ANA)
    assert r.status_code == 404
    assert "simulación" in r.json()["detail"]

    results = settings.data_dir / "results"
    results.mkdir(parents=True)
    (results / "summary.json").write_text(json.dumps({"inventory_reduction_pct": -18.5}))
    body = client.get("/impact", headers=ANA).json()
    assert body == {"summary": {"inventory_reduction_pct": -18.5}, "frontier": []}

    pl.DataFrame(
        {"policy": ["model", "baseline"], "fill_rate": [0.95, float("nan")], "inv_mxn": [1.0, 2.0]}
    ).write_parquet(results / "frontier.parquet")
    frontier = client.get("/impact", headers=ANA).json()["frontier"]
    assert frontier[0] == {"policy": "model", "fill_rate": 0.95, "inv_mxn": 1.0}
    assert frontier[1]["fill_rate"] is None
