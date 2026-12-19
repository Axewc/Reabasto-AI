"""HTTP request and response models."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

from reabasto.api.services.plan import PlanRunResult
from reabasto.api.services.proposals import ProposalView
from reabasto.domain import Explicacion, Proposal
from reabasto.store.records import (
    DecisionAction,
    ExplanationStatus,
    LoadRecord,
    ProposalStatus,
    RuleOutcome,
)


class LoadOut(BaseModel):
    id: int
    sha256: str
    filename: str
    fecha: date | None
    received_at: datetime
    user: str
    status: Literal["accepted", "rejected"]
    accepted: bool
    score: float
    rows: int
    reasons: list[str]
    report: list[RuleOutcome]

    @classmethod
    def of(cls, load: LoadRecord) -> LoadOut:
        return cls(accepted=load.status == "accepted", **load.model_dump())


class IngestResponse(LoadOut):
    duplicate: bool


class PlanRunRequest(BaseModel):
    fecha: date
    # Overrides PLAN_EXPLAIN_LIMIT for this run; 0 = explain nothing now.
    explain_limit: int | None = Field(default=None, ge=0)


class ExplainBatchRequest(BaseModel):
    fecha: date
    limit: int | None = Field(default=20, ge=0, description="None = all remaining")


class ExplainBatchResponse(BaseModel):
    fecha: date
    explained: int
    already_explained: int
    remaining: int


class PlanRunResponse(BaseModel):
    fecha: date
    modelo_version: str
    forecasts: int
    proposals_written: int
    with_order: int
    kept_decided: int
    removed_stale: int
    skipped_unknown_items: int
    explained: int
    explanations_reused: int
    explanations_pending: int

    @classmethod
    def of(cls, result: PlanRunResult) -> PlanRunResponse:
        return cls(**vars(result))


class ExplanationOut(BaseModel):
    explicacion: Explicacion
    status: ExplanationStatus
    created_at: datetime


class DecisionOut(BaseModel):
    action: DecisionAction
    cantidad_final: float
    comentario: str
    user: str
    decided_at: datetime


class ProposalOut(BaseModel):
    id: int
    fecha: date
    tienda: int
    sku: int
    status: ProposalStatus
    cantidad: float
    modelo_version: str
    created_at: datetime
    updated_at: datetime
    proposal: Proposal
    explanation: ExplanationOut | None
    decision: DecisionOut | None

    @classmethod
    def of(cls, view: ProposalView) -> ProposalOut:
        r = view.record
        return cls(
            id=r.id,
            fecha=r.fecha,
            tienda=r.tienda,
            sku=r.sku,
            status=r.status,
            cantidad=r.cantidad,
            modelo_version=r.modelo_version,
            created_at=r.created_at,
            updated_at=r.updated_at,
            proposal=r.proposal,
            explanation=(
                ExplanationOut(**view.explanation.model_dump()) if view.explanation else None
            ),
            decision=DecisionOut(**view.decision.model_dump()) if view.decision else None,
        )


class DecisionRequest(BaseModel):
    action: DecisionAction
    cantidad: float | None = Field(default=None, description="Required for adjust (>= 0)")
    comentario: str | None = Field(default=None, description="Required for adjust and reject")


class HealthOut(BaseModel):
    status: Literal["ok"]
    schema_version: int
