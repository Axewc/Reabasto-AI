"""POST /plan/run: forecast -> inventory -> policy -> proposals -> explanations.

Idempotent per `fecha`: pending proposals are overwritten in place (their ids stay
stable), decided ones are never touched, and a pending proposal whose numbers did not
change keeps its explanation instead of calling the LLM again. Only a bounded batch is
explained during the run (see `services/explanations.py`).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Protocol

from reabasto.api.services.explanations import ExplanationService
from reabasto.api.services.master_data import MasterData
from reabasto.domain import DemandForecaster, Forecast, InventorySource, Proposal
from reabasto.store.db import transaction
from reabasto.store.records import ProposalRecord
from reabasto.store.repository import (
    AuditRepository,
    ExplanationRepository,
    ProposalRepository,
)


class ProposeFn(Protocol):
    """Implemented by the policy layer as `reabasto.policy.build_proposal`."""

    def __call__(
        self,
        forecast: Forecast,
        on_hand: float,
        in_transit: float,
        *,
        familia: str,
        uom: str,
        lead_time: int,
    ) -> Proposal: ...


@dataclass
class PlanRunResult:
    fecha: date
    modelo_version: str
    forecasts: int = 0
    proposals_written: int = 0
    with_order: int = 0
    kept_decided: int = 0
    removed_stale: int = 0
    skipped_unknown_items: int = 0
    explained: int = 0
    explanations_reused: int = 0
    explanations_pending: int = 0


class PlanService:
    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        forecaster: DemandForecaster,
        inventory: InventorySource,
        propose: ProposeFn,
        explanations: ExplanationService,
        master_data: MasterData,
        clock: Callable[[], datetime],
        explain_limit: int | None = None,
    ):
        self.conn = conn
        self.forecaster = forecaster
        self.inventory = inventory
        self.propose = propose
        self.explanation_service = explanations
        self.master = master_data
        self.clock = clock
        self.explain_limit = explain_limit
        self.proposals = ProposalRepository(conn)
        self.explanations = ExplanationRepository(conn)
        self.audit = AuditRepository(conn)

    def run(self, fecha: date, user: str, *, explain_limit: int | None = None) -> PlanRunResult:
        """`explain_limit` overrides the configured batch size (None = configured)."""
        result = PlanRunResult(fecha=fecha, modelo_version=self.forecaster.version)
        forecasts = self.forecaster.forecast(fecha)
        result.forecasts = len(forecasts)
        existing = {(p.tienda, p.sku): p for p in self.proposals.find(fecha=fecha)}
        fresh = self._build_proposals(forecasts, existing, fecha, result)
        self._write_proposals(fresh, existing, result, user)
        limit = self.explain_limit if explain_limit is None else explain_limit
        batch = self.explanation_service.explain_pending(fecha, limit, user)
        result.explained = batch.explained
        result.explanations_reused = batch.already_explained
        result.explanations_pending = batch.remaining
        return result

    def _build_proposals(
        self,
        forecasts: list[Forecast],
        existing: dict[tuple[int, int], ProposalRecord],
        fecha: date,
        result: PlanRunResult,
    ) -> list[Proposal]:
        snapshot = self.inventory.snapshot(fecha)
        out = []
        for forecast in forecasts:
            key = (forecast.tienda, forecast.sku)
            if key in existing and existing[key].status != "pending":
                result.kept_decided += 1
                continue
            item = self.master.items.get(forecast.sku)
            if item is None:
                result.skipped_unknown_items += 1
                continue
            on_hand, in_transit = snapshot.get(key, (0.0, 0.0))
            out.append(
                self.propose(
                    forecast,
                    on_hand,
                    in_transit,
                    familia=item.familia,
                    uom=item.uom,
                    lead_time=item.lead_time,
                )
            )
        return out

    def _write_proposals(
        self,
        fresh: list[Proposal],
        existing: dict[tuple[int, int], ProposalRecord],
        result: PlanRunResult,
        user: str,
    ) -> None:
        now = self.clock()
        fresh_keys = {(p.tienda, p.sku) for p in fresh}
        stale = [p.id for k, p in existing.items() if p.status == "pending" and k not in fresh_keys]
        written = 0
        with_order = 0
        with transaction(self.conn):
            result.removed_stale = self.proposals.delete_pending(stale)
            for proposal in fresh:
                previous = existing.get((proposal.tienda, proposal.sku))
                proposal_id = self.proposals.upsert_pending(proposal, now)
                if proposal_id is None:  # decided by someone since we read `existing`
                    result.kept_decided += 1
                    continue
                unchanged = previous is not None and previous.proposal == proposal
                if proposal.cantidad <= 0 or not unchanged:
                    self.explanations.delete(proposal_id)  # stale or not needed
                written += 1
                with_order += proposal.cantidad > 0
            result.proposals_written = written
            result.with_order = with_order
            self.audit.append(
                at=now,
                user=user,
                action="plan.run",
                entity="plan",
                entity_id=result.fecha.isoformat(),
                detail={
                    "modelo_version": result.modelo_version,
                    "proposals_written": result.proposals_written,
                    "with_order": result.with_order,
                    "kept_decided": result.kept_decided,
                    "removed_stale": result.removed_stale,
                },
            )
