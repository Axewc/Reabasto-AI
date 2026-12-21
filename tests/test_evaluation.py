import json

import pytest

from reabasto.domain import ExplanationOutcome, Explicacion, LLMCallRecord
from reabasto.llm import ExplanationService, FakeLLMClient, LLMError, LLMOutputError
from reabasto.llm.evaluation import (
    EvalRecord,
    load_proposals,
    percentile,
    render_markdown,
    run_evaluation,
    run_name,
    summarize,
    synthetic_proposals,
    write_outputs,
    write_proposals,
)
from reabasto.llm.guardrail import proposal_risk

EXPL = Explicacion(resumen="x", factores=[], nivel_riesgo="alto", requiere_revision=False)


def test_synthetic_proposals_are_seeded_and_follow_domain_formulas():
    a, b = synthetic_proposals(30, seed=1), synthetic_proposals(30, seed=1)
    assert a == b and a != synthetic_proposals(30, seed=2)
    for p in a:
        assert p.cantidad > 0
        assert p.posicion == pytest.approx(p.existencia + p.en_transito, abs=0.01)
        assert p.cantidad >= p.nivel_objetivo - p.posicion - 1e-9
        assert p.diferencia_vs_p50 == pytest.approx(p.nivel_objetivo - p.p50, abs=0.01)
        assert p.horizonte_dias == p.lead_time_dias + 1
        assert len(p.factores) == 3
    assert {proposal_risk(p) for p in synthetic_proposals(100)} == {"alto", "medio", "bajo"}


def test_proposals_roundtrip_through_jsonl(tmp_path):
    proposals = synthetic_proposals(5)
    path = tmp_path / "props.jsonl"
    write_proposals(proposals, path)
    assert load_proposals(path) == proposals


def test_percentile_interpolates():
    assert percentile([], 0.5) == 0.0
    assert percentile([3.0, 1.0, 2.0], 0.5) == 2.0
    assert percentile([0.0, 10.0], 0.95) == pytest.approx(9.5)


def record(status, calls) -> EvalRecord:
    proposal = synthetic_proposals(1)[0]
    outcome = ExplanationOutcome(explicacion=EXPL, status=status, calls=calls)
    return EvalRecord(proposal=proposal, outcome=outcome)


def call(attempt, ok=None, error=None, issues=(), latency=1.0, tokens=(100, 50)):
    return LLMCallRecord(
        attempt=attempt,
        model="m",
        prompt_version="explain_v2@x",
        latency_s=latency,
        tokens_in=tokens[0],
        tokens_out=tokens[1],
        error=error,
        guardrail_ok=ok,
        guardrail_issues=list(issues),
    )


def test_summarize_rates_latency_and_tokens():
    records = [
        record("ok", [call(1, ok=True, latency=2.0)]),
        record(
            "retried",
            [call(1, ok=False, issues=['nivel_riesgo debe ser "alto"']), call(2, ok=True)],
        ),
        record("fallback", [call(1, error="LLMOutputError: bad"), call(2, error="LLMError: x")]),
        record("ok", [call(1, ok=True, latency=4.0)]),
    ]
    s = summarize(records)
    assert s.n == 4 and s.attempts == 6
    assert s.first_pass_rate == 0.5
    assert s.retry_rate == 0.5 and s.retry_success_rate == 0.5
    assert s.fallback_rate == 0.25
    assert s.format_failure_rate == pytest.approx(1 / 6)
    assert s.transport_failure_rate == pytest.approx(1 / 6)
    assert s.guardrail_failure_rate == 0.25 and s.risk_mismatch_rate == 0.25
    assert s.latency_p50_s == 2.0
    assert s.tokens_in == 600 and s.tokens_out == 300


def test_run_evaluation_with_fake_client_and_outputs(tmp_path):
    proposals = synthetic_proposals(3)
    queue = [LLMOutputError("bad", raw="{"), LLMError("down")]  # every call fails
    service = ExplanationService(FakeLLMClient(queue))
    seen = []
    records = run_evaluation(service, proposals, on_record=lambda i, r: seen.append(i))
    assert seen == [0, 1, 2]
    assert all(r.outcome.status == "fallback" for r in records)

    summary = summarize(records)
    meta = {"model": "fake", "prompt_version": service.prompt_version}
    name = run_name("qwen3.5:9b", "20261218T120000")
    assert name == "20261218T120000_qwen3.5-9b"
    jsonl, md = write_outputs(records, summary, meta, tmp_path / "llm_eval", name)
    lines = jsonl.read_text().splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0])["outcome"]["status"] == "fallback"
    text = md.read_text()
    assert "Plantilla de respaldo | 100%" in text and "LLMError: down" in text
    summary_json = json.loads((tmp_path / "llm_eval" / f"{name}.summary.json").read_text())
    assert summary_json["summary"]["fallback_rate"] == 1.0


def test_render_markdown_without_issues():
    records = [record("ok", [call(1, ok=True)])]
    assert "Ninguno." in render_markdown(summarize(records), {"model": "m"}, records)
