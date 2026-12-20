"""Read-only views for the Streamlit app: load history, LLM stats and the impact figure."""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
from pydantic import BaseModel

from reabasto.api.services.errors import NotFoundError
from reabasto.store.records import LoadRecord, StoredLLMCall
from reabasto.store.repository import ExplanationRepository, LLMCallRepository, LoadRepository


class LatencyStats(BaseModel):
    mean_s: float | None = None
    p50_s: float | None = None
    p95_s: float | None = None


class ModelUsage(BaseModel):
    model: str
    calls: int
    tokens_in: int
    tokens_out: int
    mean_latency_s: float


class LLMStats(BaseModel):
    explanations: int
    ok: int
    retried: int
    fallback: int
    retry_rate: float | None
    fallback_rate: float | None
    calls: int
    first_pass_guardrail_rate: float | None
    format_error_rate: float | None  # model answered but the output was invalid
    transport_error_rate: float | None  # timeout, HTTP or provider error
    latency: LatencyStats
    by_model: list[ModelUsage]


class Impact(BaseModel):
    summary: dict[str, Any]
    frontier: list[dict[str, Any]]


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile: the smallest value with at least q of the data at or below."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def latency_stats(calls: list[StoredLLMCall]) -> LatencyStats:
    values = [c.latency_s for c in calls]
    if not values:
        return LatencyStats()
    return LatencyStats(
        mean_s=round(statistics.fmean(values), 4),
        p50_s=round(_percentile(values, 0.50), 4),
        p95_s=round(_percentile(values, 0.95), 4),
    )


def usage_by_model(calls: list[StoredLLMCall]) -> list[ModelUsage]:
    groups: dict[str, list[StoredLLMCall]] = {}
    for call in calls:
        groups.setdefault(call.model, []).append(call)
    return [
        ModelUsage(
            model=model,
            calls=len(group),
            tokens_in=sum(c.tokens_in for c in group),
            tokens_out=sum(c.tokens_out for c in group),
            mean_latency_s=round(statistics.fmean(c.latency_s for c in group), 4),
        )
        for model, group in sorted(groups.items())
    ]


def aggregate_llm_stats(statuses: list[str], calls: list[StoredLLMCall]) -> LLMStats:
    """First pass = first attempt passed the guardrail; rates are over explanations."""
    counts = Counter(statuses)
    first = [c for c in calls if c.attempt == 1]
    return LLMStats(
        explanations=len(statuses),
        ok=counts["ok"],
        retried=counts["retried"],
        fallback=counts["fallback"],
        retry_rate=_rate(counts["retried"], len(statuses)),
        fallback_rate=_rate(counts["fallback"], len(statuses)),
        calls=len(calls),
        first_pass_guardrail_rate=_rate(sum(1 for c in first if c.guardrail_ok), len(first)),
        format_error_rate=_rate(sum(1 for c in calls if _is_format_error(c.error)), len(calls)),
        transport_error_rate=_rate(
            sum(1 for c in calls if c.error and not _is_format_error(c.error)), len(calls)
        ),
        latency=latency_stats(calls),
        by_model=usage_by_model(calls),
    )


def _is_format_error(error: str | None) -> bool:
    """The explainer records errors as "<ExceptionClass>: message"."""
    return bool(error) and error.startswith("LLMOutputError")


class ReportService:
    def __init__(self, conn: sqlite3.Connection, results_dir: Path):
        self.loads = LoadRepository(conn)
        self.explanations = ExplanationRepository(conn)
        self.llm_calls = LLMCallRepository(conn)
        self.results_dir = results_dir

    def load_history(self, limit: int = 100) -> list[LoadRecord]:
        return self.loads.recent(limit)

    def llm_stats(self, fecha: date | None = None) -> LLMStats:
        return aggregate_llm_stats(
            self.explanations.statuses(fecha), self.llm_calls.find(fecha=fecha)
        )

    def impact(self) -> Impact:
        summary_path = self.results_dir / "summary.json"
        if not summary_path.exists():
            raise NotFoundError(
                "Todavía no hay resultados de impacto: corre la simulación para generar "
                f"{summary_path.name} en {self.results_dir}."
            )
        frontier_path = self.results_dir / "frontier.parquet"
        frontier = (
            pl.read_parquet(frontier_path).fill_nan(None).to_dicts()
            if frontier_path.exists()
            else []
        )
        return Impact(summary=json.loads(summary_path.read_text()), frontier=frontier)
