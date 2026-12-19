"""`domain.InventorySource` backed by the operational store.

Timing convention (see reabasto.domain): an order decided at the end of day d with lead
time L is available at the start of day d + L + 1. At the end of `day` it is therefore
still in transit iff it was placed before `day` and d + L + 1 > day. Orders decided for
`day` itself are the output of today's plan, so they are not part of today's position.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Mapping
from datetime import date, timedelta

from reabasto.store.repository import DecisionRepository, StockRepository

LeadTime = Callable[[int], int] | Mapping[int, int]
SeriesKey = tuple[int, int]


def arrival_date(decided_on: date, lead_time: int) -> date:
    """First day the order can be sold: start of d + L + 1."""
    return decided_on + timedelta(days=lead_time + 1)


def _as_callable(lead_time: LeadTime) -> Callable[[int], int]:
    if callable(lead_time):
        return lead_time
    mapping = lead_time
    return lambda item_nbr: int(mapping[item_nbr])


class StoreInventorySource:
    """on_hand = latest accepted LABST on or before `day`; in_transit = open decided orders."""

    def __init__(self, conn: sqlite3.Connection, lead_time: LeadTime):
        self._stock = StockRepository(conn)
        self._decisions = DecisionRepository(conn)
        self._lead_time = _as_callable(lead_time)

    def snapshot(self, day: date) -> dict[SeriesKey, tuple[float, float]]:
        on_hand = self._stock.latest_on_hand(day)
        in_transit = self.in_transit(day)
        keys = on_hand.keys() | in_transit.keys()
        return {k: (on_hand.get(k, 0.0), in_transit.get(k, 0.0)) for k in keys}

    def in_transit(self, day: date) -> dict[SeriesKey, float]:
        totals: dict[SeriesKey, float] = {}
        before = day - timedelta(days=1)
        for proposal, decision in self._decisions.orders(until=before):
            arrives = arrival_date(proposal.fecha, self._lead_time(proposal.sku))
            if arrives > day and decision.cantidad_final > 0:
                key = (proposal.tienda, proposal.sku)
                totals[key] = totals.get(key, 0.0) + decision.cantidad_final
        return totals
