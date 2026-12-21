import random
from datetime import date, timedelta

import pytest

from reabasto.domain import Explainer, Explicacion, Factor, Proposal
from reabasto.llm import ExplanationService, FakeLLMClient, LLMError, LLMOutputError
from reabasto.llm.evaluation import synthetic_proposals
from reabasto.llm.explainer import fallback_explanation
from reabasto.llm.guardrail import check_explanation, proposal_risk

PROPOSAL = Proposal(
    fecha=date(2017, 5, 24),
    tienda=45,
    sku=105574,
    familia="GROCERY I",
    existencia=10,
    en_transito=5,
    posicion=15,
    lead_time_dias=7,
    horizonte_dias=8,
    p50=40,
    p90=55,
    nivel_objetivo=58,
    cantidad=43,
    dias_cobertura=11.6,
    diferencia_vs_p50=18,
    factores=[
        Factor(feature="lag_7", nombre="venta de hace una semana", direccion="sube", unidades=3.2)
    ],
)
GOOD = Explicacion(
    resumen="Se piden 43 piezas. La posición de 15 no cubre el P50 de 40.",
    factores=["Venta de hace una semana: sube 3.2 unidades"],
    nivel_riesgo="alto",
    requiere_revision=False,
)
INVENTED = GOOD.model_copy(update={"resumen": "Se piden 43 piezas. Es un 187% más que hoy."})
WRONG_RISK = GOOD.model_copy(update={"nivel_riesgo": "bajo"})


def run(queue):
    client = FakeLLMClient(queue)
    return ExplanationService(client).explain(PROPOSAL), client


def test_service_satisfies_the_explainer_port():
    service: Explainer = ExplanationService(FakeLLMClient([GOOD]))
    assert service.explain(PROPOSAL).status == "ok"


def test_first_attempt_ok_sends_only_the_payload():
    outcome, client = run([GOOD])
    assert outcome.status == "ok"
    assert outcome.explicacion == GOOD
    assert client.calls == [(PROPOSAL.llm_payload(), None)]
    (call,) = outcome.calls
    assert call.attempt == 1 and call.guardrail_ok is True and call.error is None
    assert call.model == "fake" and call.prompt_version.startswith("explain_v")


def test_guardrail_failure_retries_once_with_the_invalid_numbers():
    outcome, client = run([INVENTED, GOOD])
    assert outcome.status == "retried"
    assert outcome.explicacion == GOOD
    feedback = client.calls[1][1]
    assert "187%" in feedback
    assert [c.guardrail_ok for c in outcome.calls] == [False, True]
    assert "187%" in outcome.calls[0].guardrail_issues[0]


def test_wrong_risk_level_is_a_failure_not_a_silent_fix():
    outcome, client = run([WRONG_RISK, GOOD])
    assert outcome.status == "retried"
    assert '"alto"' in client.calls[1][1]


def test_two_failures_fall_back_to_the_template():
    outcome, client = run([INVENTED, WRONG_RISK])
    assert outcome.status == "fallback"
    assert len(client.calls) == 2
    assert outcome.explicacion.requiere_revision is True
    assert outcome.explicacion.nivel_riesgo == "alto"
    assert check_explanation(outcome.explicacion, PROPOSAL).ok


def test_format_error_is_recorded_and_retried_with_feedback():
    outcome, client = run([LLMOutputError("invalid Explicacion: 1 error(s)", raw="{oops"), GOOD])
    assert outcome.status == "retried"
    first = outcome.calls[0]
    assert first.error.startswith("LLMOutputError")
    assert first.raw == "{oops" and first.guardrail_ok is None
    assert "JSON" in client.calls[1][1]


def test_transport_error_is_retried_without_feedback():
    outcome, client = run([LLMError("timeout"), GOOD])
    assert outcome.status == "retried"
    assert outcome.calls[0].error == "LLMError: timeout"
    assert client.calls[1][1] is None


def test_transport_errors_twice_fall_back():
    outcome, _ = run([LLMError("down")])
    assert outcome.status == "fallback"
    assert [c.attempt for c in outcome.calls] == [1, 2]


def test_failed_attempt_latency_uses_the_injected_clock():
    ticks = iter([0.0, 1.5, 10.0, 10.25])
    service = ExplanationService(FakeLLMClient([LLMError("x")]), clock=lambda: next(ticks))
    outcome = service.explain(PROPOSAL)
    assert [c.latency_s for c in outcome.calls] == [1.5, 0.25]


def test_max_attempts_must_be_positive():
    with pytest.raises(ValueError):
        ExplanationService(FakeLLMClient(), max_attempts=0)


# --- fallback template ----------------------------------------------------------------


def random_proposal(rng: random.Random) -> Proposal:
    """Adversarial ranges: tiny and huge numbers, many decimals, KG, no factors."""
    scale = 10 ** rng.uniform(-1, 5)
    uom = rng.choice(["PC", "KG"])
    p50 = rng.uniform(0.01, 2) * scale
    p90 = p50 * rng.uniform(1, 2)
    existencia, en_transito = rng.uniform(0, 1.5) * p90, rng.uniform(0, 0.5) * p90
    posicion = existencia + en_transito
    target = p90 * rng.uniform(1, 1.2)
    cantidad = max(0.0, target - posicion)
    horizon = rng.randint(1, 15)
    return Proposal(
        fecha=date(2017, 1, 1) + timedelta(days=rng.randrange(365)),
        tienda=rng.randint(1, 54),
        sku=rng.randint(1, 2_200_000),
        familia=rng.choice(["GROCERY I", "DAIRY"]),
        uom=uom,
        existencia=existencia,
        en_transito=en_transito,
        posicion=posicion,
        lead_time_dias=horizon - 1,
        horizonte_dias=horizon,
        p50=p50,
        p90=p90,
        nivel_objetivo=target,
        cantidad=cantidad,
        dias_cobertura=(posicion + cantidad) / (p50 / horizon),
        diferencia_vs_p50=target - p50,
        factores=[
            Factor(
                feature=f"f_{i}",
                nombre=f"factor {i} de 28 días",
                direccion=rng.choice(["sube", "baja"]),
                unidades=rng.uniform(0, 1) * p50,
            )
            for i in range(rng.randint(0, 3))
        ],
    )


def test_fallback_passes_the_guardrail_for_many_random_proposals():
    rng = random.Random(7)
    proposals = [random_proposal(rng) for _ in range(500)] + synthetic_proposals(200, seed=3)
    for p in proposals:
        e = fallback_explanation(p)
        result = check_explanation(e, p)
        assert result.ok, (p.model_dump(), e.model_dump(), result.issues)
        assert e.nivel_riesgo == proposal_risk(p)
        assert e.requiere_revision
        assert len(e.factores) == len(p.factores)


def test_fallback_is_two_spanish_sentences_with_the_order():
    e = fallback_explanation(PROPOSAL)
    assert e.resumen.count(". ") == 1 and e.resumen.endswith(".")
    assert "43 piezas" in e.resumen and "SKU 105574" in e.resumen
    assert e.factores == ["venta de hace una semana: sube la demanda estimada en 3.2 piezas."]


def test_format_feedback_names_the_keys_of_the_prompt_shape():
    from reabasto.llm.explainer import format_feedback
    from reabasto.llm.schema import output_format

    class V4Client:
        output = output_format("explain_v4")

    assert "pedido, motivo" in format_feedback(V4Client(), ValueError("x"))
    assert "resumen" in format_feedback(object(), ValueError("x"))
