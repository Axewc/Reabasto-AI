"""Item and store master data used by ingest (quality context) and planning."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from reabasto.config import Assumptions


@dataclass(frozen=True)
class ItemInfo:
    familia: str
    uom: str
    lead_time: int


@dataclass(frozen=True)
class MasterData:
    stores: frozenset[int]
    items: Mapping[int, ItemInfo] = field(default_factory=dict)

    @property
    def item_ids(self) -> set[int]:
        return set(self.items)

    def uom_by_item(self) -> dict[int, str]:
        return {nbr: info.uom for nbr, info in self.items.items()}

    def lead_time(self, item_nbr: int) -> int:
        return self.items[item_nbr].lead_time


def load_master_data(clean_dir: Path, assumptions: Assumptions) -> MasterData:
    """Read `clean/{stores,items}.parquet`; lead time comes from the perishable flag."""
    stores = pl.read_parquet(clean_dir / "stores.parquet", columns=["store_nbr"])
    items = pl.read_parquet(
        clean_dir / "items.parquet", columns=["item_nbr", "family", "perishable", "uom"]
    )
    return MasterData(
        stores=frozenset(int(s) for s in stores["store_nbr"]),
        items={
            int(row["item_nbr"]): ItemInfo(
                familia=row["family"],
                uom=row["uom"],
                lead_time=assumptions.lead_time(bool(row["perishable"])),
            )
            for row in items.iter_rows(named=True)
        },
    )
