"""Turn features.sql (BigQuery dialect) into the SQL each engine runs.

The file is the single source of truth. Rendering only rewrites table references,
injects the horizon table and, for DuckDB, transpiles with SQLGlot plus the dialect
fixes SQLGlot does not do on its own.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path

import sqlglot
from sqlglot import exp

from reabasto.config import Assumptions

SQL_PATH = Path(__file__).with_name("sql") / "features.sql"


def load_feature_sql(path: Path = SQL_PATH) -> str:
    return path.read_text()


def horizons_from_assumptions(assumptions: Assumptions) -> dict[int, int]:
    """perishable flag (0/1) -> H days."""
    return {0: assumptions.horizon_days(False), 1: assumptions.horizon_days(True)}


def _horizons_subquery(horizons: Mapping[int, int]) -> exp.Expression:
    selects = [
        f"SELECT {int(p)} AS perishable, {int(h)} AS horizon_days"
        for p, h in sorted(horizons.items())
    ]
    return sqlglot.parse_one(" UNION ALL ".join(selects), read="bigquery")


def _rewrite_tables(
    tree: exp.Expression, horizons: Mapping[int, int], table_map: Mapping[str, str]
) -> exp.Expression:
    cte_names = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}

    def swap(node: exp.Expression) -> exp.Expression:
        if not isinstance(node, exp.Table) or node.name in cte_names or node.db:
            return node
        alias = node.alias or node.name
        if node.name == "horizons":
            return _horizons_subquery(horizons).subquery(alias)
        if node.name in table_map:
            return exp.to_table(table_map[node.name], dialect="bigquery").as_(alias)
        return node

    return tree.transform(swap)


def _bigquery_dayofweek_in_duckdb(tree: exp.Expression) -> exp.Expression:
    """BigQuery DAYOFWEEK is 1 = Sunday .. 7; DuckDB's is 0 = Sunday .. 6. SQLGlot keeps
    the expression as is, so shift it by one to keep BigQuery semantics."""

    def shift(node: exp.Expression) -> exp.Expression:
        if (
            isinstance(node, exp.Extract)
            and isinstance(node.this, exp.Var)
            and node.this.name.upper() == "DAYOFWEEK"
        ):
            return exp.Paren(this=exp.Add(this=node.copy(), expression=exp.Literal.number(1)))
        return node

    return tree.transform(shift)


def _date_filter(tree: exp.Expression, start: date | None, end: date | None) -> exp.Expression:
    if start is None and end is None:
        return tree
    conditions = []
    if start is not None:
        conditions.append(f"date >= DATE '{start.isoformat()}'")
    if end is not None:
        conditions.append(f"date <= DATE '{end.isoformat()}'")
    # Filter outside the window functions so history before `start` is still used.
    return (
        exp.select("*")
        .from_(tree.subquery("f"))
        .where(" AND ".join(conditions), dialect="bigquery")
    )


def render_sql(
    dialect: str,
    horizons: Mapping[int, int],
    table_map: Mapping[str, str] | None = None,
    start: date | None = None,
    end: date | None = None,
    sql: str | None = None,
) -> str:
    """SQL for `dialect` ("bigquery" or "duckdb").

    `table_map` renames source tables (e.g. "sales_daily" -> "proj.ds.sales_daily");
    unmapped names are left as they are. `start`/`end` restrict the output origins.
    """
    tree = sqlglot.parse_one(sql or load_feature_sql(), read="bigquery")
    tree = _rewrite_tables(tree, horizons, table_map or {})
    tree = _date_filter(tree, start, end)
    if dialect == "bigquery":
        return tree.sql(dialect="bigquery", pretty=True)
    if dialect == "duckdb":
        return _bigquery_dayofweek_in_duckdb(tree).sql(dialect="duckdb", pretty=True)
    raise ValueError(f"Unsupported dialect: {dialect}")
