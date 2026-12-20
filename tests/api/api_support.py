"""Fakes for every port, synthetic SAP exports and small client helpers for API tests."""

from __future__ import annotations

import io
import math
from datetime import UTC, date, datetime

import polars as pl
from fastapi.testclient import TestClient

from reabasto.api.services.master_data import ItemInfo, MasterData
from reabasto.domain import (
    ExplanationOutcome,
    Explicacion,
    Forecast,
    LLMCallRecord,
    Proposal,
)
from reabasto.ingest.sap_export import build_export, inject_errors

DAY = date(2017, 5, 24)
ANA = {"X-API-Key": "key-ana"}
BETO = {"X-API-Key": "key-beto"}
NOW = datetime(2017, 5, 24, 23, 30, tzinfo=UTC)

# store 1 and 2; item 100 is a non-perishable PC item, 200 a perishable KG item
MASTER = MasterData(
    stores=frozenset({1, 2}),
    items={
        100: ItemInfo(familia="GROCERY I", uom="PC", lead_time=7),
        200: ItemInfo(familia="DAIRY", uom="KG", lead_time=3),
    },
)


# --- fakes for every port -------------------------------------------------------------


class FakeForecaster:
    version = "fake-model-1"

    def __init__(self, by_day: dict[date, list[Forecast]] | None = None):
        self.by_day = by_day or {}
        self.calls: list[date] = []

    def forecast(self, day: date) -> list[Forecast]:
        self.calls.append(day)
        return list(self.by_day.get(day, []))


def forecast(tienda: int, sku: int, p50: float, p90: float, day: date = DAY) -> Forecast:
    return Forecast(
        fecha=day,
        tienda=tienda,
        sku=sku,
        horizonte_dias=4,
        p50=p50,
        p90=p90,
        modelo_version=FakeForecaster.version,
    )


def fake_propose(
    forecast: Forecast,
    on_hand: float,
    in_transit: float,
    *,
    familia: str,
    uom: str,
    lead_time: int,
) -> Proposal:
    """Order-up-to S = P90, like the real policy, without calibration."""
    posicion = on_hand + in_transit
    gap = max(0.0, forecast.p90 - posicion)
    cantidad = round(gap, 1) if uom == "KG" else float(math.ceil(gap))
    daily = forecast.p50 / forecast.horizonte_dias
    return Proposal(
        fecha=forecast.fecha,
        tienda=forecast.tienda,
        sku=forecast.sku,
        familia=familia,
        uom=uom,
        existencia=on_hand,
        en_transito=in_transit,
        posicion=posicion,
        lead_time_dias=lead_time,
        horizonte_dias=forecast.horizonte_dias,
        p50=forecast.p50,
        p90=forecast.p90,
        nivel_objetivo=forecast.p90,
        cantidad=cantidad,
        dias_cobertura=(posicion + cantidad) / daily if daily else 0.0,
        diferencia_vs_p50=forecast.p90 - forecast.p50,
        modelo_version=forecast.modelo_version,
    )


class FakeExplainer:
    """Returns a canned outcome; `statuses` cycles to exercise ok / retried / fallback."""

    def __init__(self, statuses: tuple[str, ...] = ("ok",)):
        self.statuses = statuses
        self.calls: list[Proposal] = []

    def explain(self, proposal: Proposal) -> ExplanationOutcome:
        status = self.statuses[len(self.calls) % len(self.statuses)]
        self.calls.append(proposal)
        first_ok = status == "ok"
        calls = [self._call(1, guardrail_ok=first_ok)]
        if status != "ok":
            calls.append(self._call(2, guardrail_ok=status == "retried"))
        return ExplanationOutcome(
            explicacion=Explicacion(
                resumen=f"Pedir {proposal.cantidad} unidades. Cubre el P90.",
                factores=["venta de hace una semana"],
                nivel_riesgo="bajo" if status == "ok" else "medio",
                requiere_revision=status == "fallback",
            ),
            status=status,
            calls=calls,
        )

    @staticmethod
    def _call(attempt: int, guardrail_ok: bool) -> LLMCallRecord:
        return LLMCallRecord(
            attempt=attempt,
            model="fake-llm",
            prompt_version="explain_v1-abc",
            latency_s=0.5 * attempt,
            tokens_in=100,
            tokens_out=20,
            raw="{}",
            guardrail_ok=guardrail_ok,
            guardrail_issues=[] if guardrail_ok else ["número inventado: 42"],
        )


# --- synthetic SAP exports ------------------------------------------------------------


def export_frame(day: date = DAY) -> pl.DataFrame:
    sales = pl.DataFrame(
        {
            "date": [day] * 4,
            "store_nbr": [1, 1, 2, 2],
            "item_nbr": [100, 200, 100, 200],
            "unit_sales": [5.0, 2.5, 3.0, 1.5],
            "returns": [0.0] * 4,
            "imputed_zero": [False] * 4,
        }
    )
    items = pl.DataFrame({"item_nbr": [100, 200], "uom": ["PC", "KG"]})
    return build_export(sales, items, day, cover_days=(2.0, 6.0))  # low stock: orders


def csv_bytes(df: pl.DataFrame) -> bytes:
    buffer = io.BytesIO()
    df.write_csv(buffer)
    return buffer.getvalue()


def valid_export(day: date = DAY) -> bytes:
    return csv_bytes(export_frame(day))


def broken_export(day: date = DAY) -> bytes:
    return csv_bytes(inject_errors(export_frame(day)))


def upload(client: TestClient, data: bytes, name: str, headers=ANA):
    return client.post("/ingest", files={"file": (name, data, "text/csv")}, headers=headers)


def proposal_id(client: TestClient, tienda: int, sku: int, day: date = DAY) -> int:
    rows = client.get("/proposals", params={"fecha": day.isoformat()}, headers=ANA).json()
    return next(p["id"] for p in rows if p["tienda"] == tienda and p["sku"] == sku)
