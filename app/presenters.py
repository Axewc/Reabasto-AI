"""Pure helpers that shape API payloads for the Streamlit views (no Streamlit, no HTTP)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

JSON = dict[str, Any]

RISK_ORDER = {"alto": 0, "medio": 1, "bajo": 2}
RISK_LABEL = {"alto": "alto", "medio": "medio", "bajo": "bajo"}
RISK_COLOR = {"alto": "red", "medio": "orange", "bajo": "green"}  # Streamlit markdown colors
STATUS_LABEL = {
    "pending": "pendiente",
    "approved": "aprobada",
    "adjusted": "ajustada",
    "rejected": "rechazada",
}
EXPLANATION_STATUS_LABEL = {
    "ok": "ok (primer intento)",
    "retried": "reintentada",
    "fallback": "fallback (texto de plantilla)",
}


def risk_of(item: JSON) -> str:
    return item["proposal"]["nivel_riesgo"]


def sort_riskiest_first(items: Iterable[JSON]) -> list[JSON]:
    """Same priority as the API's explanation queue: risk, then largest order, then id."""
    return sorted(items, key=lambda p: (RISK_ORDER[risk_of(p)], -p["cantidad"], p["id"]))


def filter_proposals(
    items: Iterable[JSON],
    *,
    riesgos: Iterable[str] = (),
    familias: Iterable[str] = (),
    tiendas: Iterable[int] = (),
    solo_con_pedido: bool = False,
) -> list[JSON]:
    """Empty filters mean "all"."""
    riesgos, familias, tiendas = set(riesgos), set(familias), set(tiendas)
    return [
        p
        for p in items
        if (not riesgos or risk_of(p) in riesgos)
        and (not familias or p["proposal"]["familia"] in familias)
        and (not tiendas or p["tienda"] in tiendas)
        and (not solo_con_pedido or p["cantidad"] > 0)
    ]


def proposal_rows(items: Iterable[JSON]) -> list[JSON]:
    """One flat row per proposal for the overview table."""
    rows = []
    for p in items:
        prop = p["proposal"]
        rows.append(
            {
                "id": p["id"],
                "riesgo": RISK_LABEL[risk_of(p)],
                "estado": STATUS_LABEL.get(p["status"], p["status"]),
                "tienda": p["tienda"],
                "sku": p["sku"],
                "familia": prop["familia"],
                "existencia": prop["existencia"],
                "en_transito": prop["en_transito"],
                "p50": prop["p50"],
                "p90": prop["p90"],
                "cantidad": p["cantidad"],
                "dias_cobertura": prop["dias_cobertura"],
                "explicada": p["explanation"] is not None,
            }
        )
    return rows


def proposal_label(p: JSON) -> str:
    return (
        f"#{p['id']} · tienda {p['tienda']} · SKU {p['sku']} · {p['proposal']['familia']} · "
        f"{RISK_LABEL[risk_of(p)]} · {p['cantidad']:g} {p['proposal']['uom']}"
    )


def load_rows(loads: Iterable[JSON]) -> list[JSON]:
    return [
        {
            "id": load["id"],
            "archivo": load["filename"],
            "fecha": load["fecha"],
            "recibido": load["received_at"],
            "usuario": load["user"],
            "estado": "aceptada" if load["status"] == "accepted" else "rechazada",
            "score": load["score"],
            "filas": load["rows"],
            "motivos": "; ".join(load["reasons"]),
        }
        for load in loads
    ]


def latest_load_date(loads: Iterable[JSON]) -> str | None:
    """Most recent `fecha` among accepted loads (ISO string), if any."""
    dates = [x["fecha"] for x in loads if x["status"] == "accepted" and x.get("fecha")]
    return max(dates) if dates else None


def family_rows(summary: JSON) -> list[JSON]:
    return [
        {
            "familia": family,
            "fill_rate": v.get("fill_rate"),
            "inventario_modelo_mxn": v.get("model_inventory_mxn"),
            "inventario_baseline_mxn": v.get("baseline_inventory_mxn"),
            "diferencia_mxn": v.get("diff_mxn"),
            "cambio_pct": v.get("change_pct"),
            "texto": v.get("texto", ""),
        }
        for family, v in summary.get("by_family", {}).items()
    ]


def frontier_points(frontier: Iterable[JSON], family: str, highlight: str | None) -> list[JSON]:
    """Frontier rows of one family, tagged with whether each is the highlighted model point."""
    rows = []
    for row in frontier:
        if row.get("family") != family:
            continue
        if row.get("avg_inventory_mxn") is None or row.get("fill_rate") is None:
            continue
        rows.append(
            {
                **row,
                "politica": "modelo" if row["policy"] == "model" else "baseline",
                "destacado": row["policy"] == "model" and row["label"] == highlight,
            }
        )
    return sorted(rows, key=lambda r: (r["policy"], r["param"]))


def pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def seconds(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f} s"


def mxn(value: float | None) -> str:
    return "—" if value is None else f"${value:,.0f}"
