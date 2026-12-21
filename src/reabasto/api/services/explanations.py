"""Explaining proposals with the LLM, separated from planning.

A local model takes ~10 s per proposal, and a day has up to one proposal per series, so
explaining everything inside `/plan/run` would block it for hours. Instead the plan run
explains a bounded batch (riskiest first) and the rest are explained on demand, one by
one from the UI or in further batches. Each explanation is written in its own short
transaction, so a slow or failing LLM never holds a database lock or loses a batch.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

from reabasto.api.services.errors import InvalidRequestError, NotFoundError
from reabasto.domain import Explainer
from reabasto.store.db import transaction
from reabasto.store.records import ProposalRecord
from reabasto.store.repository import (
    AuditRepository,
    ExplanationRepository,
    LLMCallRepository,
    ProposalRepository,
)

_RISK_ORDER = {"alto": 0, "medio": 1, "bajo": 2}


def explanation_priority(record: ProposalRecord) -> tuple[int, float, int]:
    """Riskiest first, then the largest order; id keeps the order stable."""
    return (_RISK_ORDER[record.proposal.nivel_riesgo], -record.cantidad, record.id)


@dataclass
class ExplainBatchResult:
    fecha: date
    explained: int = 0
    already_explained: int = 0
    remaining: int = 0


class ExplanationService:
    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        explainer: Explainer,
        clock: Callable[[], datetime],
    ):
        self.conn = conn
        self.explainer = explainer
        self.clock = clock
        self.proposals = ProposalRepository(conn)
        self.explanations = ExplanationRepository(conn)
        self.llm_calls = LLMCallRepository(conn)
        self.audit = AuditRepository(conn)

    def explain_pending(self, fecha: date, limit: int | None, user: str) -> ExplainBatchResult:
        """Explain up to `limit` pending proposals with an order (None = all).

        One audit row per batch that explained something, so the log says who spent
        LLM time on which day without one row per proposal."""
        result = ExplainBatchResult(fecha=fecha)
        candidates = [
            p for p in self.proposals.find(fecha=fecha, status="pending") if p.cantidad > 0
        ]
        known = self.explanations.for_proposals([p.id for p in candidates])
        todo = sorted((p for p in candidates if p.id not in known), key=explanation_priority)
        result.already_explained = len(candidates) - len(todo)
        batch = todo if limit is None else todo[: max(limit, 0)]
        for record in batch:
            self._explain(record)
            result.explained += 1
        result.remaining = len(todo) - result.explained
        if result.explained:
            with transaction(self.conn):
                self.audit.append(
                    at=self.clock(),
                    user=user,
                    action="plan.explain",
                    entity="plan",
                    entity_id=fecha.isoformat(),
                    detail={"explained": result.explained, "remaining": result.remaining},
                )
        return result

    def explain_one(self, proposal_id: int, user: str) -> None:
        """(Re)explain one proposal on demand, e.g. when someone opens it in the UI."""
        record = self.proposals.get(proposal_id)
        if record is None:
            raise NotFoundError(f"La propuesta {proposal_id} no existe.")
        if record.cantidad <= 0:
            raise InvalidRequestError("Solo se explican propuestas con pedido mayor que cero.")
        self._explain(record)
        with transaction(self.conn):
            self.audit.append(
                at=self.clock(),
                user=user,
                action="proposal.explain",
                entity="proposal",
                entity_id=str(proposal_id),
                detail={},
            )

    def _explain(self, record: ProposalRecord) -> None:
        outcome = self.explainer.explain(record.proposal)
        now = self.clock()
        with transaction(self.conn):
            self.explanations.upsert(record.id, outcome.explicacion, outcome.status, now)
            self.llm_calls.insert_many(record.id, record.proposal.llm_payload(), outcome.calls, now)
