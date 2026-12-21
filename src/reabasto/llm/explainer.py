"""Explanation service: LLM client + numeric guardrail + one retry + deterministic fallback.

Design decisions
----------------
* A wrong ``nivel_riesgo`` is a guardrail failure (it triggers the retry), not something
  code silently corrects: the risk level is deterministic, so a model that gets it wrong
  probably misread the position against the P50/P90 and its text may say the same wrong
  thing. If the retry is still wrong, the fallback template (risk from the rule) is used.
  As a consequence every accepted explanation carries the rule's risk level.
* Format failures (``LLMOutputError``) are retried with feedback naming the problem.
  Transport failures (plain ``LLMError``: timeout, HTTP, throttling) are retried once
  without feedback, because the model never saw a previous answer.
* Every attempt, failed or not, becomes an ``LLMCallRecord`` for the ``llm_calls`` table.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from reabasto.domain import ExplanationOutcome, Explicacion, LLMCallRecord, Proposal
from reabasto.llm.base import LLMClient, LLMError, LLMOutputError
from reabasto.llm.guardrail import check_explanation, proposal_risk
from reabasto.llm.schema import EXPLICACION

FORMAT_FEEDBACK = (
    "La salida no fue un JSON válido con las claves {keys} ({error}). "
    "Responde solo con ese objeto JSON."
)


def format_feedback(client: object, error: Exception) -> str:
    """Name the keys of the shape this client's prompt asks for (v4 differs from v1-v3)."""
    output = getattr(client, "output", EXPLICACION)
    return FORMAT_FEEDBACK.format(keys=", ".join(output.model.model_fields), error=error)


class ExplanationService:
    """Implements `domain.Explainer`."""

    def __init__(
        self,
        client: LLMClient,
        *,
        max_attempts: int = 2,
        clock: Callable[[], float] = time.perf_counter,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.client = client
        self.max_attempts = max_attempts
        self._clock = clock

    @property
    def model(self) -> str:
        return getattr(self.client, "model", "unknown")

    @property
    def prompt_version(self) -> str:
        return getattr(self.client, "prompt_version", "unknown")

    def explain(self, proposal: Proposal) -> ExplanationOutcome:
        payload = proposal.llm_payload()
        calls: list[LLMCallRecord] = []
        feedback: str | None = None
        for attempt in range(1, self.max_attempts + 1):
            record, explicacion, feedback = self._attempt(attempt, proposal, payload, feedback)
            calls.append(record)
            if explicacion is not None:
                status = "ok" if attempt == 1 else "retried"
                return ExplanationOutcome(explicacion=explicacion, status=status, calls=calls)
        return ExplanationOutcome(
            explicacion=fallback_explanation(proposal), status="fallback", calls=calls
        )

    def _attempt(
        self, attempt: int, proposal: Proposal, payload: dict, feedback: str | None
    ) -> tuple[LLMCallRecord, Explicacion | None, str | None]:
        """One call. Returns the record, the accepted explanation (or None) and the
        feedback for the next attempt."""
        base = {"attempt": attempt, "model": self.model, "prompt_version": self.prompt_version}
        start = self._clock()
        try:
            result = self.client.explain(payload, feedback=feedback)
        except LLMOutputError as e:
            record = LLMCallRecord(
                **base, latency_s=self._clock() - start, raw=e.raw, error=_error_text(e)
            )
            return record, None, format_feedback(self.client, e)
        except LLMError as e:
            record = LLMCallRecord(**base, latency_s=self._clock() - start, error=_error_text(e))
            return record, None, None

        check = check_explanation(result.explicacion, proposal)
        record = LLMCallRecord(
            attempt=attempt,
            model=result.model,
            prompt_version=result.prompt_version,
            latency_s=result.latency_s,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            raw=result.raw,
            guardrail_ok=check.ok,
            guardrail_issues=list(check.issues),
        )
        if check.ok:
            return record, result.explicacion, None
        return record, None, check.feedback()


def _error_text(e: LLMError) -> str:
    """`LLMOutputError: ...` vs `LLMError: ...`, so metrics can tell format from transport."""
    return f"{type(e).__name__}: {e}"


# --- deterministic fallback -----------------------------------------------------------

_UOM = {"PC": "piezas", "KG": "kg"}


def _qty(x: float) -> str:
    """Thousands separator and at most one decimal; always within guardrail tolerance."""
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.1f}"


def _factor_text(nombre: str, direccion: str, unidades: float, uom: str) -> str:
    verbo = "sube" if direccion == "sube" else "baja"
    return f"{nombre}: {verbo} la demanda estimada en {_qty(unidades)} {uom}."


def fallback_explanation(proposal: Proposal) -> Explicacion:
    """Template used when the model fails twice. Built only from payload numbers, so it
    passes the guardrail by construction (tested over random proposals)."""
    p = proposal
    uom = _UOM[p.uom]
    resumen = (
        f"Se propone pedir {_qty(p.cantidad)} {uom} del SKU {p.sku} en la tienda {p.tienda} "
        f"para llegar a un nivel objetivo de {_qty(p.nivel_objetivo)} {uom} y cubrir "
        f"{_qty(p.dias_cobertura)} días. "
        f"La posición actual es de {_qty(p.posicion)} {uom} frente a una demanda esperada "
        f"(P50) de {_qty(p.p50)} y alta (P90) de {_qty(p.p90)} en {p.horizonte_dias} días; "
        "la explicación automática no estuvo disponible y conviene revisarla."
    )
    factores = [_factor_text(f.nombre, f.direccion, f.unidades, uom) for f in p.factores]
    return Explicacion(
        resumen=resumen,
        factores=factores,
        nivel_riesgo=proposal_risk(p),
        requiere_revision=True,
    )
