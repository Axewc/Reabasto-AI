"""Time splits with a horizon gap.

A row at origin t carries the target y_h = sales over t+1 .. t+H. It may only be used in a
segment if that whole window lies inside the segment, i.e. t + H <= segment end. That is
the H-day gap: without it the last training rows would learn from validation sales.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import polars as pl

from reabasto.features.schema import TARGET


def target_end() -> pl.Expr:
    return pl.col("date") + pl.duration(days=pl.col("horizon_days").cast(pl.Int64))


def labelled_rows(df: pl.DataFrame, start: date, end: date) -> pl.DataFrame:
    """Origins >= start whose target window ends on or before `end`, with a known target."""
    return df.filter(
        (pl.col("date") >= start) & (target_end() <= pl.lit(end)) & pl.col(TARGET).is_not_null()
    )


@dataclass(frozen=True)
class Fold:
    """Rolling origin: fit on targets that end before `cutoff`, score origins in
    [cutoff, cutoff + 6] whose targets end by `score_end`."""

    number: int
    cutoff: date
    score_end: date

    @property
    def origin_end(self) -> date:
        return self.cutoff + timedelta(days=6)

    def train_rows(self, df: pl.DataFrame, train_start: date) -> pl.DataFrame:
        return labelled_rows(df, train_start, self.cutoff - timedelta(days=1))

    def score_rows(self, df: pl.DataFrame) -> pl.DataFrame:
        rows = labelled_rows(df, self.cutoff, self.score_end)
        return rows.filter(pl.col("date") <= self.origin_end)


def weekly_folds(valid_start: date, valid_end: date) -> list[Fold]:
    folds = []
    cutoff = valid_start
    while cutoff <= valid_end:
        folds.append(Fold(len(folds), cutoff, valid_end))
        cutoff += timedelta(days=7)
    return folds
