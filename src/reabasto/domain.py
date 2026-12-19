"""Contracts shared between layers.

Every module talks to the others through the types and column names defined here, so a
layer can be rebuilt (or faked in tests) without touching its neighbours.

Timing convention used across forecast, policy and simulation
-------------------------------------------------------------
* Decisions happen at the **end of day t**, after day t's sales are known.
* An order placed at the end of day t spends L full days in transit and is available
  at the **start of day t + L + 1**.
* With daily review (R = 1) that order must cover demand on days t+1 .. t+H, H = L + R.
  This is the target the model forecasts (``y_h``) and the window the policy protects.
"""

from __future__ import annotations

from datetime import date
from typing import Literal, Protocol

from pydantic import BaseModel, Field, computed_field

# --- frame schemas (column names) ----------------------------------------------------

SERIES_KEYS = ("store_nbr", "item_nbr")

# One row per series and forecast origin. Quantile columns are named q{alpha*100:02d}.
# q50 and q90 are always present; extra quantiles (q80, q85, q95, ...) are optional and
# are what the simulation sweeps for the inventory vs fill-rate frontier.
FORECAST_KEYS = ("date", "store_nbr", "item_nbr")
FORECAST_REQUIRED = (*FORECAST_KEYS, "horizon_days", "q50", "q90")


def quantile_column(alpha: float) -> str:
    """0.9 -> 'q90', 0.85 -> 'q85'."""
    return f"q{round(alpha * 100):02d}"


RiskLevel = Literal["bajo", "medio", "alto"]


def risk_level(posicion: float, p50: float, p90: float) -> RiskLevel:
    """Business rule for stockout risk: does the inventory position cover P50 / P90?

    Computed in code, never by the LLM: the explanation must quote it, not derive it.
    """
    if posicion < p50:
        return "alto"
    if posicion < p90:
        return "medio"
    return "bajo"


# --- explanation inputs ---------------------------------------------------------------


class Factor(BaseModel):
    """One driver of a forecast, already translated to business language."""

    feature: str = Field(description="Technical feature name, e.g. lag_7")
    nombre: str = Field(description="Business name from features/glossary.yaml")
    direccion: Literal["sube", "baja"]
    unidades: float = Field(description="Contribution to the P50, in units (absolute value)")


class Forecast(BaseModel):
    """Horizon-demand forecast for one series at the end of `fecha`."""

    fecha: date
    tienda: int
    sku: int
    horizonte_dias: int
    p50: float
    p90: float
    factores: list[Factor] = Field(default_factory=list)
    modelo_version: str = ""


class Proposal(BaseModel):
    """A replenishment proposal: what `/plan/run` stores and what the LLM explains.

    Every number the explanation may quote is computed here; the LLM never does math.
    """

    fecha: date
    tienda: int = Field(description="WERKS")
    sku: int = Field(description="MATNR")
    familia: str
    uom: Literal["PC", "KG"] = "PC"
    existencia: float = Field(description="On hand at end of day (LABST)")
    en_transito: float
    posicion: float = Field(description="existencia + en_transito")
    lead_time_dias: int
    horizonte_dias: int
    p50: float
    p90: float
    nivel_objetivo: float = Field(description="Order-up-to level S (calibrated P90)")
    cantidad: float = Field(ge=0, description="max(0, S - posicion), rounded by uom")
    dias_cobertura: float = Field(description="(posicion + cantidad) / (p50 / horizonte)")
    diferencia_vs_p50: float = Field(description="nivel_objetivo - p50 (safety stock)")
    factores: list[Factor] = Field(default_factory=list)
    modelo_version: str = ""

    @computed_field  # serialized with the proposal, so the LLM copies it
    @property
    def nivel_riesgo(self) -> RiskLevel:
        return risk_level(self.posicion, self.p50, self.p90)

    def llm_payload(self) -> dict:
        """The only data that leaves the process towards an LLM provider."""
        return self.model_dump(mode="json")


# --- explanation outputs --------------------------------------------------------------


class Explicacion(BaseModel):
    """Structured business explanation of one replenishment proposal."""

    resumen: str = Field(description="Two sentences in Spanish for a purchasing analyst.")
    factores: list[str] = Field(description="Main drivers of the order, in business language.")
    nivel_riesgo: RiskLevel
    requiere_revision: bool


class LLMCallRecord(BaseModel):
    """One attempt against the model; one row of the `llm_calls` table."""

    attempt: int
    model: str
    prompt_version: str
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    raw: str = ""
    error: str | None = None  # transport or format failure
    guardrail_ok: bool | None = None  # None when there was no valid output to check
    guardrail_issues: list[str] = Field(default_factory=list)


class ExplanationOutcome(BaseModel):
    """Final explanation plus the audit trail of how it was obtained."""

    explicacion: Explicacion
    status: Literal["ok", "retried", "fallback"]
    calls: list[LLMCallRecord] = Field(default_factory=list)


# --- ports (implemented by other layers, faked in tests) ------------------------------


class DemandForecaster(Protocol):
    """Implemented by the models layer (MLflow @champion)."""

    version: str

    def forecast(self, day: date) -> list[Forecast]:
        """Forecasts for every series at the end of `day`, using data up to `day` only."""
        ...


class Explainer(Protocol):
    """Implemented by the LLM layer: client + numeric guardrail + retry + fallback."""

    def explain(self, proposal: Proposal) -> ExplanationOutcome: ...


class InventorySource(Protocol):
    """Implemented by the store layer from the latest accepted load and open orders."""

    def snapshot(self, day: date) -> dict[tuple[int, int], tuple[float, float]]:
        """(store_nbr, item_nbr) -> (on_hand, in_transit) at the end of `day`."""
        ...
