"""In-memory stand-in for the Reabasto API, served through httpx.MockTransport."""

from __future__ import annotations

import json
from typing import Any

import httpx

KEY = "demo-key"
DAY = "2017-05-24"


def proposal(
    pid: int,
    *,
    tienda: int = 1,
    sku: int = 100,
    familia: str = "DAIRY",
    cantidad: float = 10.0,
    posicion: float = 5.0,
    p50: float = 8.0,
    p90: float = 12.0,
    status: str = "pending",
    explained: bool = False,
) -> dict[str, Any]:
    risk = "alto" if posicion < p50 else "medio" if posicion < p90 else "bajo"
    explanation = None
    if explained:
        explanation = {
            "explicacion": {
                "resumen": f"Resumen de la propuesta {pid}. Segunda oración.",
                "factores": ["Ventas recientes altas"],
                "nivel_riesgo": risk,
                "requiere_revision": risk == "alto",
            },
            "status": "ok",
            "created_at": "2026-12-20T10:00:00Z",
        }
    return {
        "id": pid,
        "fecha": DAY,
        "tienda": tienda,
        "sku": sku,
        "status": status,
        "cantidad": cantidad,
        "modelo_version": "v1",
        "created_at": "2026-12-20T10:00:00Z",
        "updated_at": "2026-12-20T10:00:00Z",
        "proposal": {
            "fecha": DAY,
            "tienda": tienda,
            "sku": sku,
            "familia": familia,
            "uom": "PC",
            "existencia": posicion,
            "en_transito": 0.0,
            "posicion": posicion,
            "lead_time_dias": 2,
            "horizonte_dias": 3,
            "p50": p50,
            "p90": p90,
            "nivel_objetivo": p90,
            "cantidad": cantidad,
            "dias_cobertura": 4.2,
            "diferencia_vs_p50": p90 - p50,
            "factores": [
                {
                    "feature": "lag_7",
                    "nombre": "Ventas hace 7 días",
                    "direccion": "sube",
                    "unidades": 1.5,
                }
            ],
            "modelo_version": "v1",
            "nivel_riesgo": risk,
        },
        "explanation": explanation,
        "decision": None,
    }


LOAD = {
    "id": 1,
    "sha256": "abc",
    "filename": "ventas_2017-05-24.csv",
    "fecha": DAY,
    "received_at": "2026-12-20T09:00:00Z",
    "user": "demo",
    "status": "accepted",
    "accepted": True,
    "score": 1.0,
    "rows": 120,
    "reasons": [],
    "report": [
        {"rule_id": "R1", "severity": "error", "message": "ok", "failed_rows": 0, "passed": True}
    ],
}

IMPACT = {
    "summary": {
        "headline": "−28.2% inventario en MXN con el mismo fill rate (95.3%)",
        "comparison_point": "q90",
        "total": {
            "fill_rate": 0.953,
            "model_inventory_mxn": 1_900_000.0,
            "baseline_inventory_mxn": 2_600_000.0,
            "diff_mxn": -700_000.0,
            "change_pct": -28.2,
        },
        "by_family": {"DAIRY": {"fill_rate": 0.97, "change_pct": -25.7, "texto": "x"}},
    },
    "frontier": [
        {
            "policy": p,
            "param": k,
            "label": lab,
            "family": fam,
            "avg_inventory_mxn": inv,
            "fill_rate": fr,
            "total_cost_mxn": 1.0,
        }
        for fam in ("total", "DAIRY")
        for p, k, lab, inv, fr in (
            ("model", 0.8, "q80", 1.3e6, 0.92),
            ("model", 0.9, "q90", 1.9e6, 0.95),
            ("baseline", 3.0, "k=3", 2.0e6, 0.93),
            ("baseline", 4.0, "k=4", 2.7e6, 0.96),
        )
    ],
}

LLM_STATS = {
    "explanations": 2,
    "ok": 1,
    "retried": 1,
    "fallback": 0,
    "retry_rate": 0.5,
    "fallback_rate": 0.0,
    "calls": 3,
    "first_pass_guardrail_rate": 0.5,
    "format_error_rate": 0.0,
    "latency": {"mean_s": 9.0, "p50_s": 8.5, "p95_s": 12.0},
    "by_model": [
        {
            "model": "qwen3.5:9b",
            "calls": 3,
            "tokens_in": 900,
            "tokens_out": 300,
            "mean_latency_s": 9.0,
        }
    ],
}


class FakeApi:
    """Routes requests to canned data and records them; `fail` forces a status per path."""

    def __init__(self) -> None:
        self.proposals = {
            1: proposal(1, cantidad=4.0, posicion=10.0, explained=True),  # medio
            2: proposal(2, tienda=2, sku=200, familia="GROCERY I", cantidad=30.0, posicion=1.0),
            3: proposal(3, cantidad=0.0, posicion=20.0),  # bajo, no order
        }
        self.requests: list[httpx.Request] = []
        self.fail: dict[str, tuple[int, Any]] = {}
        self.impact: dict[str, Any] | None = IMPACT

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path, method = request.url.path, request.method
        if path in self.fail:
            status, detail = self.fail[path]
            return httpx.Response(status, json={"detail": detail})
        if path != "/health" and request.headers.get("X-API-Key") != KEY:
            return httpx.Response(401, json={"detail": "X-API-Key no reconocida."})
        if path == "/health":
            return httpx.Response(200, json={"status": "ok", "schema_version": 3})
        if path == "/loads":
            return httpx.Response(200, json=[LOAD])
        if path == "/proposals":
            status = request.url.params.get("status")
            items = [p for p in self.proposals.values() if not status or p["status"] == status]
            return httpx.Response(200, json=items)
        if path.startswith("/proposals/") and path.endswith("/decision"):
            return self._decide(int(path.split("/")[2]), json.loads(request.content))
        if path.startswith("/proposals/") and path.endswith("/explain"):
            pid = int(path.split("/")[2])
            p = self.proposals[pid]
            self.proposals[pid] = proposal(pid, cantidad=p["cantidad"], explained=True)
            return httpx.Response(200, json=self.proposals[pid])
        if path == "/impact":
            if self.impact is None:
                return httpx.Response(404, json={"detail": "Todavía no hay resultados."})
            return httpx.Response(200, json=self.impact)
        if path == "/llm/stats":
            return httpx.Response(200, json=LLM_STATS)
        if path == "/plan/run":
            return httpx.Response(
                200,
                json={
                    "fecha": DAY,
                    "modelo_version": "v1",
                    "proposals_written": 3,
                    "with_order": 2,
                    "explained": 1,
                    "explanations_pending": 1,
                    "kept_decided": 0,
                },
            )
        if path == "/plan/explain":
            return httpx.Response(
                200, json={"fecha": DAY, "explained": 1, "already_explained": 1, "remaining": 0}
            )
        if path == "/orders/export":
            return httpx.Response(
                200,
                text="EBELN,WERKS\n",
                headers={
                    "Content-Disposition": 'attachment; filename="orders_20170524.csv"',
                    "X-Order-Lines": "1",
                },
            )
        if path == "/ingest" and method == "POST":
            return httpx.Response(201, json={**LOAD, "id": 2, "duplicate": False})
        return httpx.Response(404, json={"detail": "Not Found"})

    def _decide(self, pid: int, body: dict[str, Any]) -> httpx.Response:
        p = self.proposals[pid]
        if p["status"] != "pending":
            return httpx.Response(409, json={"detail": f"La propuesta {pid} ya fue decidida."})
        if body["action"] in ("adjust", "reject") and not body.get("comentario"):
            return httpx.Response(422, json={"detail": "Ajustar o rechazar exige un comentario."})
        status = {"approve": "approved", "adjust": "adjusted", "reject": "rejected"}
        final = {"approve": p["cantidad"], "adjust": body.get("cantidad"), "reject": 0.0}
        p["status"] = status[body["action"]]
        p["decision"] = {
            "action": body["action"],
            "cantidad_final": final[body["action"]],
            "comentario": body.get("comentario") or "",
            "user": "demo",
            "decided_at": "2026-12-20T11:00:00Z",
        }
        return httpx.Response(200, json=p)
