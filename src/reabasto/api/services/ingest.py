"""POST /ingest: hash, validate, record the load and keep accepted rows."""

from __future__ import annotations

import hashlib
import io
import re
import sqlite3
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import polars as pl

from reabasto.api.services.master_data import MasterData
from reabasto.quality.rules import Context, LoadReport, RuleResult, validate
from reabasto.store.db import transaction
from reabasto.store.records import LoadRecord, NewLoad, RuleOutcome, StockRow
from reabasto.store.repository import AuditRepository, LoadRepository, StockRepository

FILENAME_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")


@dataclass(frozen=True)
class IngestResult:
    load: LoadRecord
    duplicate: bool


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def date_from_filename(filename: str) -> date | None:
    match = FILENAME_DATE.search(filename)
    if not match:
        return None
    try:
        return date.fromisoformat(match.group(1))
    except ValueError:
        return None


def date_from_rows(df: pl.DataFrame) -> date | None:
    """Most common parseable FKDAT, so a few bad rows do not move the expected date."""
    if "FKDAT" not in df.columns:
        return None
    parsed = df["FKDAT"].cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d", strict=False)
    values = [d for d in parsed.to_list() if d is not None]
    return Counter(values).most_common(1)[0][0] if values else None


def read_export(data: bytes) -> pl.DataFrame | None:
    """Every column as text: type problems are for the quality rules to report."""
    try:
        return pl.read_csv(io.BytesIO(data), infer_schema_length=0)
    except (pl.exceptions.PolarsError, UnicodeDecodeError):
        return None


def unreadable_report() -> LoadReport:
    fail = RuleResult("Q01", "blocking", "file is empty or is not a readable CSV", 0, False)
    return LoadReport(score=0.0, accepted=False, rows=0, results=[fail])


def typed_rows(df: pl.DataFrame) -> pl.DataFrame:
    """Accepted export with proper types (safe: the rules already checked every cast)."""
    return df.select(
        pl.col("FKDAT").str.strptime(pl.Date, "%Y%m%d"),
        pl.col("WERKS").cast(pl.Int64),
        pl.col("MATNR").cast(pl.Int64),
        pl.col("FKIMG").cast(pl.Float64),
        pl.col("MEINS"),
        pl.col("LABST").cast(pl.Float64),
    )


def stock_rows(typed: pl.DataFrame) -> list[StockRow]:
    return [
        StockRow(
            fecha=row["FKDAT"],
            store_nbr=row["WERKS"],
            item_nbr=row["MATNR"],
            labst=row["LABST"],
            uom=row["MEINS"],
        )
        for row in typed.iter_rows(named=True)
    ]


class IngestService:
    def __init__(
        self,
        conn: sqlite3.Connection,
        master_data: MasterData,
        ingested_dir: Path,
        clock: Callable[[], datetime],
    ):
        self.conn = conn
        self.master = master_data
        self.ingested_dir = ingested_dir
        self.clock = clock
        self.loads = LoadRepository(conn)
        self.stock = StockRepository(conn)
        self.audit = AuditRepository(conn)

    def ingest(self, filename: str, data: bytes, user: str) -> IngestResult:
        digest = sha256_hex(data)
        seen = self.loads.get_by_sha(digest)
        if seen is not None:
            return IngestResult(load=seen, duplicate=True)

        now = self.clock()
        df = read_export(data)
        fecha = date_from_filename(filename) or (date_from_rows(df) if df is not None else None)
        report = self._validate(df, fecha, now.date())
        new = NewLoad(
            sha256=digest,
            filename=filename,
            fecha=fecha,
            received_at=now,
            user=user,
            status="accepted" if report.accepted else "rejected",
            score=report.score,
            rows=report.rows,
            reasons=report.reasons(),
            report=[RuleOutcome(**vars(r)) for r in report.results],
        )
        try:
            load_id = self._store(new, df)
        except sqlite3.IntegrityError:
            # A concurrent retry of the same file won the race: answer like a duplicate.
            seen = self.loads.get_by_sha(digest)
            if seen is None:
                raise
            return IngestResult(load=seen, duplicate=True)
        return IngestResult(load=LoadRecord(id=load_id, **new.model_dump()), duplicate=False)

    def _store(self, new: NewLoad, df: pl.DataFrame | None) -> int:
        with transaction(self.conn):
            load_id = self.loads.insert(new)
            if new.status == "accepted" and df is not None and new.fecha is not None:
                self._keep_accepted(load_id, df, new.fecha)
            self.audit.append(
                at=new.received_at,
                user=new.user,
                action="load.ingest",
                entity="load",
                entity_id=load_id,
                detail={"filename": new.filename, "status": new.status, "score": new.score},
            )
        return load_id

    def _validate(self, df: pl.DataFrame | None, fecha: date | None, today: date) -> LoadReport:
        if df is None or df.height == 0:
            return unreadable_report()
        ctx = Context(
            known_stores=set(self.master.stores),
            known_items=self.master.item_ids,
            expected_date=fecha,
            today=today,
            uom_by_item=self.master.uom_by_item(),
            recent_row_counts=self.loads.recent_row_counts(fecha) if fecha else [],
        )
        return validate(df, ctx)

    def _keep_accepted(self, load_id: int, df: pl.DataFrame, fecha: date) -> None:
        typed = typed_rows(df)
        self.stock.insert_many(load_id, stock_rows(typed))
        self.ingested_dir.mkdir(parents=True, exist_ok=True)
        typed.write_parquet(self.ingested_dir / f"ventas_{fecha.isoformat()}.parquet")
