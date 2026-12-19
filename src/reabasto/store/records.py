"""Pydantic views of stored rows. Repositories return these, never raw sqlite3.Row."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from reabasto.domain import Explicacion, LLMCallRecord, Proposal

LoadStatus = Literal["accepted", "rejected"]
ProposalStatus = Literal["pending", "approved", "adjusted", "rejected"]
DecisionAction = Literal["approve", "adjust", "reject"]
ExplanationStatus = Literal["ok", "retried", "fallback"]

DECIDED_STATUS: dict[str, ProposalStatus] = {
    "approve": "approved",
    "adjust": "adjusted",
    "reject": "rejected",
}


class RuleOutcome(BaseModel):
    rule_id: str
    severity: str
    message: str
    failed_rows: int
    passed: bool


class NewLoad(BaseModel):
    sha256: str
    filename: str
    fecha: date | None
    received_at: datetime
    user: str
    status: LoadStatus
    score: float
    rows: int
    reasons: list[str] = Field(default_factory=list)
    report: list[RuleOutcome] = Field(default_factory=list)


class LoadRecord(NewLoad):
    id: int


class StockRow(BaseModel):
    fecha: date
    store_nbr: int
    item_nbr: int
    labst: float
    uom: str


class ProposalRecord(BaseModel):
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


class ExplanationRecord(BaseModel):
    proposal_id: int
    explicacion: Explicacion
    status: ExplanationStatus
    created_at: datetime


class StoredLLMCall(LLMCallRecord):
    id: int
    proposal_id: int
    created_at: datetime


class NewDecision(BaseModel):
    proposal_id: int
    action: DecisionAction
    cantidad_final: float = Field(ge=0)
    comentario: str = ""
    user: str
    decided_at: datetime


class DecisionRecord(NewDecision):
    id: int


class AuditEntry(BaseModel):
    id: int
    at: datetime
    user: str
    action: str
    entity: str
    entity_id: str | None
    detail: dict[str, Any] = Field(default_factory=dict)
