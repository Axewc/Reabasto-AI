"""GET /orders/export: approved and adjusted orders as an SAP-style purchase-order CSV."""

from __future__ import annotations

import csv
import io
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from reabasto.store.db import transaction
from reabasto.store.inventory import arrival_date
from reabasto.store.records import DecisionRecord, ProposalRecord
from reabasto.store.repository import AuditRepository, DecisionRepository

ORDER_COLUMNS = ["EBELN", "EBELP", "MATNR", "WERKS", "MENGE", "MEINS", "EINDT"]


@dataclass(frozen=True)
class OrderExport:
    fecha: date
    path: Path
    lines: int
    csv_text: str


def po_number(fecha: date, tienda: int) -> str:
    """EBELN: one purchase order per plant and day, SAP-like '45' + yymmdd + plant."""
    return f"45{fecha:%y%m%d}{tienda:02d}"


def format_quantity(cantidad: float, uom: str) -> str:
    return f"{cantidad:.1f}" if uom == "KG" else str(int(round(cantidad)))


def order_rows(orders: list[tuple[ProposalRecord, DecisionRecord]]) -> list[dict[str, str]]:
    """One line per non-zero order; EBELP counts 10, 20, ... within each EBELN."""
    rows, next_item = [], {}
    for record, decision in orders:
        if decision.cantidad_final <= 0:
            continue
        proposal = record.proposal
        ebeln = po_number(record.fecha, record.tienda)
        next_item[ebeln] = next_item.get(ebeln, 0) + 10
        eindt = arrival_date(record.fecha, proposal.lead_time_dias)
        rows.append(
            {
                "EBELN": ebeln,
                "EBELP": f"{next_item[ebeln]:05d}",
                "MATNR": str(record.sku),
                "WERKS": str(record.tienda),
                "MENGE": format_quantity(decision.cantidad_final, proposal.uom),
                "MEINS": proposal.uom,
                "EINDT": f"{eindt:%Y%m%d}",
            }
        )
    return rows


def to_csv(rows: list[dict[str, str]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=ORDER_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


class OrderService:
    def __init__(self, conn: sqlite3.Connection, outbox_dir: Path, clock: Callable[[], datetime]):
        self.conn = conn
        self.outbox_dir = outbox_dir
        self.clock = clock
        self.decisions = DecisionRepository(conn)
        self.audit = AuditRepository(conn)

    def export(self, fecha: date, user: str) -> OrderExport:
        rows = order_rows(self.decisions.orders(fecha=fecha))
        text = to_csv(rows)
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        path = self.outbox_dir / f"orders_{fecha:%Y%m%d}.csv"
        path.write_text(text)
        with transaction(self.conn):
            self.audit.append(
                at=self.clock(),
                user=user,
                action="orders.export",
                entity="orders",
                entity_id=fecha.isoformat(),
                detail={"lines": len(rows), "path": path.name},
            )
        return OrderExport(fecha=fecha, path=path, lines=len(rows), csv_text=text)
