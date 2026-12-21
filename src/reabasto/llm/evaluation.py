"""Evaluation harness: run proposals through `ExplanationService` and measure it.

Proposals come from a JSONL of `Proposal`s (real ones, once `/plan/run` exists) or from a
seeded synthetic generator. Comparing models means running the *same* proposals (same
file or same seed) through the *same* guardrail and changing only the client.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

from pydantic import BaseModel

from reabasto.domain import Explainer, ExplanationOutcome, Factor, Proposal

# --- proposals ------------------------------------------------------------------------

_SIM_START = date(2017, 5, 24)
_SIM_DAYS = 84
_STORES = (44, 45, 46, 47, 3)
_FAMILIES = {"GROCERY I": (7, 8), "DAIRY": (3, 4)}  # (lead time, horizon)
_FACTORS = (
    ("lag_7", "venta de hace una semana"),
    ("rolling_mean_28", "promedio de venta de las últimas 4 semanas"),
    ("rolling_mean_7", "promedio de venta de la última semana"),
    ("onpromotion_h", "días con promoción en el horizonte"),
    ("payday_h", "días de quincena en el horizonte"),
    ("holiday_h", "feriados en el horizonte"),
    ("dow_profile", "patrón por día de la semana"),
    ("trend_28", "tendencia de las últimas 4 semanas"),
    ("store_transactions", "afluencia de la tienda"),
)


def synthetic_proposal(rng: random.Random) -> Proposal:
    """A plausible proposal following the domain formulas (S = calibrated P90,
    cantidad = max(0, S - posicion), coverage = (posicion + cantidad) / daily P50)."""
    familia = rng.choice(list(_FAMILIES))
    lead_time, horizon = _FAMILIES[familia]
    uom = "KG" if familia == "GROCERY I" and rng.random() < 0.1 else "PC"
    daily = rng.lognormvariate(math.log(12), 0.9)
    p50 = round(daily * horizon, 2)
    p90 = round(p50 * (1 + rng.uniform(0.15, 0.6)), 2)
    target = round(p90 * rng.uniform(1.02, 1.12), 2)
    # Pick the risk band first so the sample covers alto / medio / bajo.
    low, high = rng.choices(
        [(0.2 * p50, 0.95 * p50), (p50, 0.98 * p90), (p90, 0.98 * target)],
        weights=(0.4, 0.35, 0.25),
    )[0]
    posicion_raw = rng.uniform(low, high)
    en_transito = round(posicion_raw * rng.choice((0, 0, 0.3, 0.5)), 1 if uom == "KG" else 0)
    existencia = round(posicion_raw - en_transito, 1 if uom == "KG" else 0)
    posicion = round(existencia + en_transito, 2)
    gap = max(0.0, target - posicion)
    cantidad = round(math.ceil(gap * 10) / 10, 1) if uom == "KG" else float(math.ceil(gap))
    factores = [
        Factor(
            feature=feature,
            nombre=nombre,
            direccion=rng.choice(("sube", "sube", "baja")),
            unidades=round(p50 * rng.uniform(0.03, 0.3), 1),
        )
        for feature, nombre in rng.sample(_FACTORS, 3)
    ]
    return Proposal(
        fecha=_SIM_START + timedelta(days=rng.randrange(_SIM_DAYS)),
        tienda=rng.choice(_STORES),
        sku=rng.randrange(100_000, 2_100_000),
        familia=familia,
        uom=uom,
        existencia=existencia,
        en_transito=en_transito,
        posicion=posicion,
        lead_time_dias=lead_time,
        horizonte_dias=horizon,
        p50=p50,
        p90=p90,
        nivel_objetivo=target,
        cantidad=cantidad,
        dias_cobertura=round((posicion + cantidad) / (p50 / horizon), 1),
        diferencia_vs_p50=round(target - p50, 2),
        factores=factores,
        modelo_version="synthetic",
    )


def synthetic_proposals(n: int, seed: int = 42) -> list[Proposal]:
    """Only proposals with an order (cantidad > 0), like the ones `/plan/run` explains."""
    rng = random.Random(seed)
    proposals: list[Proposal] = []
    while len(proposals) < n:
        proposal = synthetic_proposal(rng)
        if proposal.cantidad > 0:
            proposals.append(proposal)
    return proposals


def load_proposals(path: Path) -> list[Proposal]:
    lines = path.read_text().splitlines()
    return [Proposal.model_validate_json(line) for line in lines if line.strip()]


def write_proposals(proposals: Iterable[Proposal], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(p.model_dump_json() + "\n" for p in proposals))


# --- running --------------------------------------------------------------------------


class EvalRecord(BaseModel):
    proposal: Proposal
    outcome: ExplanationOutcome


def run_evaluation(
    service: Explainer,
    proposals: Iterable[Proposal],
    on_record: Callable[[int, EvalRecord], None] | None = None,
) -> list[EvalRecord]:
    records = []
    for i, proposal in enumerate(proposals):
        record = EvalRecord(proposal=proposal, outcome=service.explain(proposal))
        records.append(record)
        if on_record:
            on_record(i, record)
    return records


# --- metrics --------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalSummary:
    n: int
    attempts: int
    first_pass_rate: float  # first attempt valid and passed the guardrail
    retry_rate: float  # proposals that needed a second attempt
    retry_success_rate: float  # of those, how many the retry fixed
    fallback_rate: float
    format_failure_rate: float  # attempts with LLMOutputError / attempts
    transport_failure_rate: float  # attempts with a transport LLMError / attempts
    guardrail_failure_rate: float  # valid outputs rejected by the guardrail / valid outputs
    risk_mismatch_rate: float  # valid outputs with the wrong nivel_riesgo / valid outputs
    latency_p50_s: float  # per proposal, all attempts
    latency_p95_s: float
    call_latency_p50_s: float  # per attempt
    tokens_in: int
    tokens_out: int


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 1]); 0.0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _rate(num: int, den: int) -> float:
    return num / den if den else 0.0


def summarize(records: list[EvalRecord]) -> EvalSummary:
    calls = [c for r in records for c in r.outcome.calls]
    valid = [c for c in calls if c.guardrail_ok is not None]
    first = [r.outcome.calls[0] for r in records if r.outcome.calls]
    retried = [r for r in records if len(r.outcome.calls) > 1]
    per_proposal = [sum(c.latency_s for c in r.outcome.calls) for r in records]
    return EvalSummary(
        n=len(records),
        attempts=len(calls),
        first_pass_rate=_rate(sum(c.guardrail_ok is True for c in first), len(records)),
        retry_rate=_rate(len(retried), len(records)),
        retry_success_rate=_rate(sum(r.outcome.status == "retried" for r in retried), len(retried)),
        fallback_rate=_rate(sum(r.outcome.status == "fallback" for r in records), len(records)),
        format_failure_rate=_rate(
            sum((c.error or "").startswith("LLMOutputError") for c in calls), len(calls)
        ),
        transport_failure_rate=_rate(
            sum((c.error or "").startswith("LLMError") for c in calls), len(calls)
        ),
        guardrail_failure_rate=_rate(sum(c.guardrail_ok is False for c in valid), len(valid)),
        risk_mismatch_rate=_rate(
            sum(any(i.startswith("nivel_riesgo") for i in c.guardrail_issues) for c in valid),
            len(valid),
        ),
        latency_p50_s=percentile(per_proposal, 0.5),
        latency_p95_s=percentile(per_proposal, 0.95),
        call_latency_p50_s=percentile([c.latency_s for c in calls], 0.5),
        tokens_in=sum(c.tokens_in for c in calls),
        tokens_out=sum(c.tokens_out for c in calls),
    )


# --- outputs --------------------------------------------------------------------------


def run_name(model: str, timestamp: str) -> str:
    safe_model = "".join(ch if ch.isalnum() or ch in "-." else "-" for ch in model)
    return f"{timestamp}_{safe_model}"


def _pct(x: float) -> str:
    return f"{x:.0%}"


def render_markdown(summary: EvalSummary, meta: dict, records: list[EvalRecord]) -> str:
    s = summary
    lines = [
        f"# Evaluación LLM: {meta.get('model', '?')}",
        "",
        *(f"- **{k}:** {v}" for k, v in meta.items()),
        "",
        "| Métrica | Valor |",
        "| --- | --- |",
        f"| Propuestas | {s.n} |",
        f"| Intentos | {s.attempts} |",
        f"| Pasa el guardrail al primer intento | {_pct(s.first_pass_rate)} |",
        f"| Reintentos | {_pct(s.retry_rate)} (los arregla: {_pct(s.retry_success_rate)}) |",
        f"| Plantilla de respaldo | {_pct(s.fallback_rate)} |",
        f"| Fallas de formato (por intento) | {_pct(s.format_failure_rate)} |",
        f"| Fallas de transporte (por intento) | {_pct(s.transport_failure_rate)} |",
        f"| Rechazos del guardrail (por salida válida) | {_pct(s.guardrail_failure_rate)} |",
        f"| nivel_riesgo incorrecto (por salida válida) | {_pct(s.risk_mismatch_rate)} |",
        f"| Latencia por propuesta p50 / p95 | {s.latency_p50_s:.2f} s / {s.latency_p95_s:.2f} s |",
        f"| Latencia por llamada p50 | {s.call_latency_p50_s:.2f} s |",
        f"| Tokens entrada / salida | {s.tokens_in} / {s.tokens_out} |",
        "",
        "## Problemas del guardrail",
        "",
    ]
    issues = [
        f"- tienda {r.proposal.tienda}, SKU {r.proposal.sku}, intento {c.attempt}: "
        + (c.error or "; ".join(c.guardrail_issues))
        for r in records
        for c in r.outcome.calls
        if c.error or c.guardrail_issues
    ]
    lines += issues or ["Ninguno."]
    return "\n".join(lines) + "\n"


def write_outputs(
    records: list[EvalRecord], summary: EvalSummary, meta: dict, out_dir: Path, name: str
) -> tuple[Path, Path]:
    """Per-proposal JSONL plus a markdown summary, both named `<timestamp>_<model>`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / f"{name}.jsonl"
    jsonl.write_text("".join(r.model_dump_json() + "\n" for r in records))
    md = out_dir / f"{name}.md"
    md.write_text(render_markdown(summary, meta, records))
    (out_dir / f"{name}.summary.json").write_text(
        json.dumps({"meta": meta, "summary": asdict(summary)}, indent=2, ensure_ascii=False)
    )
    return jsonl, md


__all__ = [
    "EvalRecord",
    "EvalSummary",
    "load_proposals",
    "percentile",
    "render_markdown",
    "run_evaluation",
    "run_name",
    "summarize",
    "synthetic_proposal",
    "synthetic_proposals",
    "write_outputs",
    "write_proposals",
]
