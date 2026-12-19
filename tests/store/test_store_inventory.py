from datetime import date, datetime, timedelta

import pytest

from reabasto.domain import Proposal
from reabasto.store.db import connect, init_db
from reabasto.store.inventory import StoreInventorySource, arrival_date
from reabasto.store.records import DECIDED_STATUS, NewDecision, NewLoad, StockRow
from reabasto.store.repository import (
    DecisionRepository,
    LoadRepository,
    ProposalRepository,
    StockRepository,
)

NOW = datetime(2017, 6, 1, 12, 0)
D10 = date(2017, 5, 10)


@pytest.fixture
def conn(tmp_path):
    init_db(tmp_path / "state.sqlite")
    conn = connect(tmp_path / "state.sqlite")
    yield conn
    conn.close()


def add_load(conn, fecha: date, labst: dict[tuple[int, int], float], status="accepted") -> int:
    load_id = LoadRepository(conn).insert(
        NewLoad(
            sha256=f"{fecha}-{status}-{sorted(labst.items())}",
            filename=f"ventas_{fecha}.csv",
            fecha=fecha,
            received_at=NOW,
            user="ana",
            status=status,
            score=1.0,
            rows=len(labst),
        )
    )
    rows = [
        StockRow(fecha=fecha, store_nbr=s, item_nbr=i, labst=q, uom="PC")
        for (s, i), q in labst.items()
    ]
    StockRepository(conn).insert_many(load_id, rows)
    return load_id


def proposal(fecha: date, tienda: int, sku: int, cantidad: float, lead: int = 3) -> Proposal:
    return Proposal(
        fecha=fecha,
        tienda=tienda,
        sku=sku,
        familia="DAIRY",
        existencia=0,
        en_transito=0,
        posicion=0,
        lead_time_dias=lead,
        horizonte_dias=lead + 1,
        p50=cantidad,
        p90=cantidad,
        nivel_objetivo=cantidad,
        cantidad=cantidad,
        dias_cobertura=1,
        diferencia_vs_p50=0,
    )


def add_order(conn, fecha, tienda, sku, cantidad, action="approve", final=None) -> int:
    proposals = ProposalRepository(conn)
    pid = proposals.upsert_pending(proposal(fecha, tienda, sku, cantidad), NOW)
    if action is not None:
        proposals.mark_decided(pid, DECIDED_STATUS[action], NOW)
        DecisionRepository(conn).insert(
            NewDecision(
                proposal_id=pid,
                action=action,
                cantidad_final=cantidad if final is None else final,
                comentario="" if action == "approve" else "motivo",
                user="ana",
                decided_at=NOW,
            )
        )
    return pid


def test_arrival_follows_the_timing_convention():
    # decided at the end of day 10 with L=3: in transit 11, 12, 13; sellable from day 14
    assert arrival_date(D10, 3) == date(2017, 5, 14)


def test_order_is_in_transit_until_its_arrival_day(conn):
    add_order(conn, D10, 1, 100, 12)
    source = StoreInventorySource(conn, lead_time={100: 3})
    days = {d: D10 + timedelta(days=d) for d in range(6)}
    in_transit = {d: source.in_transit(day).get((1, 100), 0.0) for d, day in days.items()}
    # not part of day 10's own position; open on days 11-13; received at the start of 14
    assert in_transit == {0: 0.0, 1: 12.0, 2: 12.0, 3: 12.0, 4: 0.0, 5: 0.0}


def test_only_approved_and_adjusted_orders_count(conn):
    add_order(conn, D10, 1, 100, 10)  # approve -> 10
    add_order(conn, D10, 1, 200, 10, action="adjust", final=4)  # adjusted -> 4
    add_order(conn, D10, 2, 100, 10, action="reject")
    add_order(conn, D10, 2, 200, 10, action=None)  # still pending
    add_order(conn, D10 - timedelta(days=1), 1, 100, 5)  # earlier order, same series
    source = StoreInventorySource(conn, lead_time=lambda item: 3)
    assert source.in_transit(D10 + timedelta(days=1)) == {(1, 100): 15.0, (1, 200): 4.0}


def test_lead_time_is_per_item(conn):
    add_order(conn, D10, 1, 100, 10)
    add_order(conn, D10, 1, 200, 10)
    source = StoreInventorySource(conn, lead_time={100: 7, 200: 3})
    assert source.in_transit(date(2017, 5, 14)) == {(1, 100): 10.0}


def test_on_hand_is_latest_accepted_load_on_or_before_day(conn):
    add_load(conn, date(2017, 5, 8), {(1, 100): 50, (1, 200): 7})
    add_load(conn, date(2017, 5, 9), {(1, 100): 40})
    add_load(conn, date(2017, 5, 10), {(1, 100): 999}, status="rejected")
    add_load(conn, date(2017, 5, 11), {(1, 100): 1})  # after the day: ignored
    source = StoreInventorySource(conn, lead_time={})
    assert source.snapshot(D10) == {(1, 100): (40.0, 0.0), (1, 200): (7.0, 0.0)}


def test_snapshot_joins_on_hand_and_in_transit(conn):
    add_load(conn, D10, {(1, 100): 6})
    add_order(conn, D10 - timedelta(days=1), 1, 100, 9)
    add_order(conn, D10 - timedelta(days=1), 2, 100, 3)
    source = StoreInventorySource(conn, lead_time={100: 3})
    assert source.snapshot(D10) == {(1, 100): (6.0, 9.0), (2, 100): (0.0, 3.0)}
