"""Read proposals with their explanation and decision; record human decisions."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

from reabasto.api.services.errors import ConflictError, InvalidRequestError, NotFoundError
from reabasto.store.db import transaction
from reabasto.store.records import (
    DECIDED_STATUS,
    DecisionAction,
    DecisionRecord,
    ExplanationRecord,
    NewDecision,
    ProposalRecord,
    ProposalStatus,
)
from reabasto.store.repository import (
    AuditRepository,
    DecisionRepository,
    ExplanationRepository,
    ProposalRepository,
)


@dataclass(frozen=True)
class ProposalView:
    record: ProposalRecord
    explanation: ExplanationRecord | None
    decision: DecisionRecord | None


def final_quantity(
    action: DecisionAction, proposed: float, cantidad: float | None, comentario: str
) -> float:
    """Business rules of a decision; returns the quantity that will be ordered."""
    if action in ("adjust", "reject") and not comentario:
        raise InvalidRequestError("Ajustar o rechazar una propuesta exige un comentario.")
    if action == "adjust":
        if cantidad is None or cantidad < 0:
            raise InvalidRequestError("Ajustar exige una cantidad mayor o igual a cero.")
        return cantidad
    if action == "reject":
        return 0.0
    return proposed


class ProposalService:
    def __init__(self, conn: sqlite3.Connection, clock: Callable[[], datetime]):
        self.conn = conn
        self.clock = clock
        self.proposals = ProposalRepository(conn)
        self.explanations = ExplanationRepository(conn)
        self.decisions = DecisionRepository(conn)
        self.audit = AuditRepository(conn)

    def list(
        self, fecha: date | None = None, status: ProposalStatus | None = None
    ) -> list[ProposalView]:
        return self._views(self.proposals.find(fecha=fecha, status=status))

    def get(self, proposal_id: int) -> ProposalView:
        record = self.proposals.get(proposal_id)
        if record is None:
            raise NotFoundError(f"No existe la propuesta {proposal_id}.")
        return self._views([record])[0]

    def decide(
        self,
        proposal_id: int,
        action: DecisionAction,
        cantidad: float | None,
        comentario: str | None,
        user: str,
    ) -> ProposalView:
        record = self.proposals.get(proposal_id)
        if record is None:
            raise NotFoundError(f"No existe la propuesta {proposal_id}.")
        if record.status != "pending":
            raise ConflictError(f"La propuesta {proposal_id} ya fue decidida ({record.status}).")
        note = (comentario or "").strip()
        decision = NewDecision(
            proposal_id=proposal_id,
            action=action,
            cantidad_final=final_quantity(action, record.cantidad, cantidad, note),
            comentario=note,
            user=user,
            decided_at=self.clock(),
        )
        self._record_decision(record, decision)
        return self.get(proposal_id)

    def _record_decision(self, record: ProposalRecord, decision: NewDecision) -> None:
        try:
            with transaction(self.conn):
                if not self.proposals.mark_decided(
                    record.id, DECIDED_STATUS[decision.action], decision.decided_at
                ):
                    raise ConflictError(f"La propuesta {record.id} ya fue decidida.")
                self.decisions.insert(decision)
                self.audit.append(
                    at=decision.decided_at,
                    user=decision.user,
                    action=f"proposal.{decision.action}",
                    entity="proposal",
                    entity_id=record.id,
                    detail={
                        "fecha": record.fecha.isoformat(),
                        "tienda": record.tienda,
                        "sku": record.sku,
                        "cantidad_propuesta": record.cantidad,
                        "cantidad_final": decision.cantidad_final,
                        "comentario": decision.comentario,
                    },
                )
        except sqlite3.IntegrityError as exc:
            raise ConflictError(f"La propuesta {record.id} ya fue decidida.") from exc

    def _views(self, records: list[ProposalRecord]) -> list[ProposalView]:
        ids = [r.id for r in records]
        explanations = self.explanations.for_proposals(ids)
        decisions = self.decisions.for_proposals(ids)
        return [ProposalView(r, explanations.get(r.id), decisions.get(r.id)) for r in records]
