"""Repositories over sqlite3: explicit SQL in, Pydantic records out.

Each repository wraps one connection and never commits by itself: callers group
writes with `reabasto.store.db.transaction` so a request is all-or-nothing.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import date, datetime
from typing import Any

from reabasto.domain import Explicacion, LLMCallRecord, Proposal
from reabasto.store.records import (
    AuditEntry,
    DecisionRecord,
    ExplanationRecord,
    ExplanationStatus,
    LoadRecord,
    NewDecision,
    NewLoad,
    ProposalRecord,
    ProposalStatus,
    StockRow,
    StoredLLMCall,
)


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _placeholders(values: Sequence[Any]) -> str:
    return ",".join("?" for _ in values)


class LoadRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def insert(self, load: NewLoad) -> int:
        cur = self.conn.execute(
            """INSERT INTO loads (sha256, filename, fecha, received_at, user, status, score,
                                  rows, reasons, report)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                load.sha256,
                load.filename,
                load.fecha.isoformat() if load.fecha else None,
                load.received_at.isoformat(),
                load.user,
                load.status,
                load.score,
                load.rows,
                _dumps(load.reasons),
                _dumps([r.model_dump() for r in load.report]),
            ),
        )
        return int(cur.lastrowid)

    def get_by_sha(self, sha256: str) -> LoadRecord | None:
        row = self.conn.execute("SELECT * FROM loads WHERE sha256 = ?", (sha256,)).fetchone()
        return self._record(row) if row else None

    def recent(self, limit: int = 100) -> list[LoadRecord]:
        rows = self.conn.execute("SELECT * FROM loads ORDER BY id DESC LIMIT ?", (limit,))
        return [self._record(r) for r in rows]

    def recent_row_counts(self, before: date, limit: int = 28) -> list[int]:
        """Row counts of the latest accepted loads dated before `before`."""
        rows = self.conn.execute(
            """SELECT rows FROM loads
               WHERE status = 'accepted' AND fecha IS NOT NULL AND fecha < ?
               ORDER BY fecha DESC, id DESC LIMIT ?""",
            (before.isoformat(), limit),
        )
        return [int(r["rows"]) for r in rows]

    @staticmethod
    def _record(row: sqlite3.Row) -> LoadRecord:
        data = dict(row)
        data["reasons"] = json.loads(data["reasons"])
        data["report"] = json.loads(data["report"])
        return LoadRecord.model_validate(data)


class StockRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def insert_many(self, load_id: int, rows: Iterable[StockRow]) -> None:
        self.conn.executemany(
            """INSERT INTO stock (load_id, fecha, store_nbr, item_nbr, labst, uom)
               VALUES (?, ?, ?, ?, ?, ?)""",
            ((load_id, r.fecha.isoformat(), r.store_nbr, r.item_nbr, r.labst, r.uom) for r in rows),
        )

    def latest_on_hand(self, day: date) -> dict[tuple[int, int], float]:
        """Per series, LABST from the latest accepted load dated on or before `day`."""
        rows = self.conn.execute(
            """SELECT store_nbr, item_nbr, labst FROM (
                   SELECT s.store_nbr, s.item_nbr, s.labst,
                          ROW_NUMBER() OVER (
                              PARTITION BY s.store_nbr, s.item_nbr
                              ORDER BY s.fecha DESC, s.load_id DESC, s.id DESC
                          ) AS rn
                   FROM stock s JOIN loads l ON l.id = s.load_id
                   WHERE l.status = 'accepted' AND s.fecha <= ?
               ) WHERE rn = 1""",
            (day.isoformat(),),
        )
        return {(int(r["store_nbr"]), int(r["item_nbr"])): float(r["labst"]) for r in rows}


class ProposalRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def upsert_pending(self, proposal: Proposal, now: datetime) -> int | None:
        """Insert, or overwrite the row for the same key only while it is still pending.

        Returns the proposal id, or None if that key was already decided.
        """
        payload = proposal.model_dump_json()
        row = self.conn.execute(
            """INSERT INTO proposals (fecha, tienda, sku, payload, cantidad, status,
                                      modelo_version, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?)
               ON CONFLICT (fecha, tienda, sku) DO UPDATE SET
                   payload = excluded.payload,
                   cantidad = excluded.cantidad,
                   modelo_version = excluded.modelo_version,
                   updated_at = excluded.updated_at
               WHERE proposals.status = 'pending'
               RETURNING id""",
            (
                proposal.fecha.isoformat(),
                proposal.tienda,
                proposal.sku,
                payload,
                proposal.cantidad,
                proposal.modelo_version,
                now.isoformat(),
                now.isoformat(),
            ),
        ).fetchone()
        return None if row is None else int(row["id"])

    def get(self, proposal_id: int) -> ProposalRecord | None:
        row = self.conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
        return self._record(row) if row else None

    def find(
        self, fecha: date | None = None, status: ProposalStatus | None = None
    ) -> list[ProposalRecord]:
        where, params = [], []
        if fecha is not None:
            where.append("fecha = ?")
            params.append(fecha.isoformat())
        if status is not None:
            where.append("status = ?")
            params.append(status)
        sql = "SELECT * FROM proposals"
        if where:
            sql += " WHERE " + " AND ".join(where)
        rows = self.conn.execute(sql + " ORDER BY fecha, tienda, sku", params)
        return [self._record(r) for r in rows]

    def delete_pending(self, ids: Sequence[int]) -> int:
        if not ids:
            return 0
        cur = self.conn.execute(
            f"DELETE FROM proposals WHERE status = 'pending' AND id IN ({_placeholders(ids)})",
            list(ids),
        )
        return cur.rowcount

    def mark_decided(self, proposal_id: int, status: ProposalStatus, now: datetime) -> bool:
        """pending -> decided; False if someone else decided first."""
        cur = self.conn.execute(
            "UPDATE proposals SET status = ?, updated_at = ? WHERE id = ? AND status = 'pending'",
            (status, now.isoformat(), proposal_id),
        )
        return cur.rowcount == 1

    @staticmethod
    def _record(row: sqlite3.Row) -> ProposalRecord:
        data = dict(row)
        data["proposal"] = Proposal.model_validate_json(data.pop("payload"))
        return ProposalRecord.model_validate(data)


class ExplanationRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def upsert(
        self,
        proposal_id: int,
        explicacion: Explicacion,
        status: ExplanationStatus,
        now: datetime,
    ) -> None:
        self.conn.execute(
            """INSERT INTO explanations (proposal_id, payload, status, nivel_riesgo,
                                         requiere_revision, created_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT (proposal_id) DO UPDATE SET
                   payload = excluded.payload,
                   status = excluded.status,
                   nivel_riesgo = excluded.nivel_riesgo,
                   requiere_revision = excluded.requiere_revision,
                   created_at = excluded.created_at""",
            (
                proposal_id,
                explicacion.model_dump_json(),
                status,
                explicacion.nivel_riesgo,
                int(explicacion.requiere_revision),
                now.isoformat(),
            ),
        )

    def delete(self, proposal_id: int) -> None:
        self.conn.execute("DELETE FROM explanations WHERE proposal_id = ?", (proposal_id,))

    def for_proposals(self, ids: Sequence[int]) -> dict[int, ExplanationRecord]:
        if not ids:
            return {}
        rows = self.conn.execute(
            f"SELECT * FROM explanations WHERE proposal_id IN ({_placeholders(ids)})", list(ids)
        )
        return {int(r["proposal_id"]): self._record(r) for r in rows}

    def statuses(self, fecha: date | None = None) -> list[ExplanationStatus]:
        sql = "SELECT e.status FROM explanations e JOIN proposals p ON p.id = e.proposal_id"
        params: list[str] = []
        if fecha is not None:
            sql += " WHERE p.fecha = ?"
            params.append(fecha.isoformat())
        return [r["status"] for r in self.conn.execute(sql, params)]

    @staticmethod
    def _record(row: sqlite3.Row) -> ExplanationRecord:
        return ExplanationRecord(
            proposal_id=row["proposal_id"],
            explicacion=Explicacion.model_validate_json(row["payload"]),
            status=row["status"],
            created_at=row["created_at"],
        )


class LLMCallRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def insert_many(
        self,
        proposal_id: int,
        llm_input: dict[str, Any],
        calls: Iterable[LLMCallRecord],
        now: datetime,
    ) -> None:
        payload = _dumps(llm_input)
        self.conn.executemany(
            """INSERT INTO llm_calls (proposal_id, created_at, attempt, model, prompt_version,
                                      latency_s, tokens_in, tokens_out, input, raw, error,
                                      guardrail_ok, guardrail_issues)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                (
                    proposal_id,
                    now.isoformat(),
                    c.attempt,
                    c.model,
                    c.prompt_version,
                    c.latency_s,
                    c.tokens_in,
                    c.tokens_out,
                    payload,
                    c.raw,
                    c.error,
                    None if c.guardrail_ok is None else int(c.guardrail_ok),
                    _dumps(c.guardrail_issues),
                )
                for c in calls
            ),
        )

    def find(self, fecha: date | None = None) -> list[StoredLLMCall]:
        sql = "SELECT c.* FROM llm_calls c JOIN proposals p ON p.id = c.proposal_id"
        params: list[str] = []
        if fecha is not None:
            sql += " WHERE p.fecha = ?"
            params.append(fecha.isoformat())
        rows = self.conn.execute(sql + " ORDER BY c.id", params)
        return [self._record(r) for r in rows]

    @staticmethod
    def _record(row: sqlite3.Row) -> StoredLLMCall:
        data = dict(row)
        data.pop("input")
        data["guardrail_issues"] = json.loads(data["guardrail_issues"])
        ok = data["guardrail_ok"]
        data["guardrail_ok"] = None if ok is None else bool(ok)
        return StoredLLMCall.model_validate(data)


class DecisionRepository:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def insert(self, decision: NewDecision) -> int:
        """Raises sqlite3.IntegrityError if the proposal already has a decision."""
        cur = self.conn.execute(
            """INSERT INTO decisions (proposal_id, action, cantidad_final, comentario, user,
                                      decided_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                decision.proposal_id,
                decision.action,
                decision.cantidad_final,
                decision.comentario,
                decision.user,
                decision.decided_at.isoformat(),
            ),
        )
        return int(cur.lastrowid)

    def for_proposals(self, ids: Sequence[int]) -> dict[int, DecisionRecord]:
        if not ids:
            return {}
        rows = self.conn.execute(
            f"SELECT * FROM decisions WHERE proposal_id IN ({_placeholders(ids)})", list(ids)
        )
        return {int(r["proposal_id"]): DecisionRecord.model_validate(dict(r)) for r in rows}

    def orders(
        self, fecha: date | None = None, until: date | None = None
    ) -> list[tuple[ProposalRecord, DecisionRecord]]:
        """Approved or adjusted proposals with their decision, optionally filtered by date."""
        sql = """SELECT p.*, d.id AS d_id, d.action AS d_action,
                        d.cantidad_final AS d_cantidad_final, d.comentario AS d_comentario,
                        d.user AS d_user, d.decided_at AS d_decided_at
                 FROM proposals p JOIN decisions d ON d.proposal_id = p.id
                 WHERE d.action IN ('approve', 'adjust')"""
        params: list[str] = []
        if fecha is not None:
            sql += " AND p.fecha = ?"
            params.append(fecha.isoformat())
        if until is not None:
            sql += " AND p.fecha <= ?"
            params.append(until.isoformat())
        rows = self.conn.execute(sql + " ORDER BY p.fecha, p.tienda, p.sku", params)
        return [self._order(r) for r in rows]

    @staticmethod
    def _order(row: sqlite3.Row) -> tuple[ProposalRecord, DecisionRecord]:
        data = dict(row)
        decision = DecisionRecord(
            id=data.pop("d_id"),
            proposal_id=data["id"],
            action=data.pop("d_action"),
            cantidad_final=data.pop("d_cantidad_final"),
            comentario=data.pop("d_comentario"),
            user=data.pop("d_user"),
            decided_at=data.pop("d_decided_at"),
        )
        data["proposal"] = Proposal.model_validate_json(data.pop("payload"))
        return ProposalRecord.model_validate(data), decision


class AuditRepository:
    """Append-only: the schema's triggers reject UPDATE and DELETE on audit_log."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def append(
        self,
        *,
        at: datetime,
        user: str,
        action: str,
        entity: str,
        entity_id: str | int | None = None,
        detail: dict[str, Any] | None = None,
    ) -> int:
        cur = self.conn.execute(
            """INSERT INTO audit_log (at, user, action, entity, entity_id, detail)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                at.isoformat(),
                user,
                action,
                entity,
                None if entity_id is None else str(entity_id),
                _dumps(detail or {}),
            ),
        )
        return int(cur.lastrowid)

    def recent(self, entity: str | None = None, limit: int = 100) -> list[AuditEntry]:
        sql, params = "SELECT * FROM audit_log", []
        if entity is not None:
            sql += " WHERE entity = ?"
            params.append(entity)
        rows = self.conn.execute(sql + " ORDER BY id DESC LIMIT ?", [*params, limit])
        return [self._record(r) for r in rows]

    @staticmethod
    def _record(row: sqlite3.Row) -> AuditEntry:
        data = dict(row)
        data["detail"] = json.loads(data["detail"])
        return AuditEntry.model_validate(data)
