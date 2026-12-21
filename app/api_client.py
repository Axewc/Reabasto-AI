"""Thin HTTP client for the Reabasto API, used by the Streamlit app.

The app never reads SQLite, Parquet or MLflow: every read and every decision goes through
this client, so the API validates it and the audit log records who did it. Errors are
mapped to a small hierarchy with Spanish, user-facing messages.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from typing import Any

import httpx

JSON = dict[str, Any]

DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_S = 30.0
# /plan/run and the explain endpoints call the LLM (~10 s per proposal with a local model).
SLOW_TIMEOUT_S = 900.0


class ApiError(Exception):
    """An API call failed; `message` is ready to show to the user."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class ApiUnavailableError(ApiError):
    """The API did not answer (down, wrong URL or timeout)."""


class ApiAuthError(ApiError):
    """401: missing or unknown X-API-Key."""


@dataclass(frozen=True)
class OrderExport:
    filename: str
    content: bytes
    lines: int


def error_detail(response: httpx.Response) -> str:
    """The API's `detail` as one string (FastAPI 422s carry a list of validation errors)."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, str) and detail:
        return detail
    if isinstance(detail, list) and detail:
        parts = []
        for item in detail:
            if isinstance(item, dict):
                loc = ".".join(str(p) for p in item.get("loc", []) if p != "body")
                msg = item.get("msg", "")
                parts.append(f"{loc}: {msg}" if loc else msg)
            else:
                parts.append(str(item))
        return "; ".join(parts)
    return response.text.strip() or response.reason_phrase or "Error desconocido"


class ReabastoClient:
    def __init__(
        self,
        base_url: str = DEFAULT_URL,
        api_key: str = "",
        *,
        timeout: float = DEFAULT_TIMEOUT_S,
        slow_timeout: float = SLOW_TIMEOUT_S,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.slow_timeout = slow_timeout
        headers = {"X-API-Key": api_key} if api_key else {}
        self._http = httpx.Client(
            base_url=self.base_url, headers=headers, timeout=timeout, transport=transport
        )

    @classmethod
    def from_env(cls, transport: httpx.BaseTransport | None = None) -> ReabastoClient:
        """REABASTO_API_URL (default http://127.0.0.1:8000) and REABASTO_API_KEY."""
        return cls(
            os.environ.get("REABASTO_API_URL", DEFAULT_URL),
            os.environ.get("REABASTO_API_KEY", ""),
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> ReabastoClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --- transport and error mapping ---------------------------------------------------

    def _request(self, method: str, path: str, *, slow: bool = False, **kwargs) -> httpx.Response:
        if slow:
            kwargs["timeout"] = self.slow_timeout
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise ApiUnavailableError(
                f"La API en {self.base_url} no respondió a tiempo ({method} {path})."
            ) from exc
        except httpx.TransportError as exc:
            raise ApiUnavailableError(
                f"No se pudo conectar con la API en {self.base_url}. "
                "Revisa que esté corriendo (`make api`) y el valor de REABASTO_API_URL."
            ) from exc
        if response.is_success:
            return response
        detail = error_detail(response)
        if response.status_code == 401:
            raise ApiAuthError(
                f"La API rechazó la llave ({detail}). Define REABASTO_API_KEY con una llave "
                "de API_KEYS del servidor y reinicia la app.",
                401,
            )
        if response.status_code == 503:
            raise ApiError(f"Servicio no disponible: {detail}", 503)
        raise ApiError(detail, response.status_code)

    def _json(self, method: str, path: str, **kwargs) -> Any:
        return self._request(method, path, **kwargs).json()

    @staticmethod
    def _params(**values: Any) -> dict[str, str]:
        return {
            k: v.isoformat() if isinstance(v, date) else str(v)
            for k, v in values.items()
            if v is not None
        }

    # --- endpoints ---------------------------------------------------------------------

    def health(self) -> JSON:
        return self._json("GET", "/health")

    def list_proposals(self, fecha: date | None = None, status: str | None = None) -> list[JSON]:
        return self._json("GET", "/proposals", params=self._params(fecha=fecha, status=status))

    def get_proposal(self, proposal_id: int) -> JSON:
        return self._json("GET", f"/proposals/{proposal_id}")

    def explain_proposal(self, proposal_id: int) -> JSON:
        return self._json("POST", f"/proposals/{proposal_id}/explain", slow=True)

    def decide(
        self,
        proposal_id: int,
        action: str,
        *,
        cantidad: float | None = None,
        comentario: str | None = None,
    ) -> JSON:
        body = {"action": action, "cantidad": cantidad, "comentario": comentario}
        return self._json("POST", f"/proposals/{proposal_id}/decision", json=body)

    def run_plan(self, fecha: date, explain_limit: int | None = None) -> JSON:
        body = {"fecha": fecha.isoformat(), "explain_limit": explain_limit}
        return self._json("POST", "/plan/run", json=body, slow=True)

    def explain_batch(self, fecha: date, limit: int | None = 20) -> JSON:
        body = {"fecha": fecha.isoformat(), "limit": limit}
        return self._json("POST", "/plan/explain", json=body, slow=True)

    def export_orders(self, fecha: date) -> OrderExport:
        response = self._request("GET", "/orders/export", params=self._params(fecha=fecha))
        disposition = response.headers.get("Content-Disposition", "")
        filename = f"orders_{fecha:%Y%m%d}.csv"
        if 'filename="' in disposition:
            filename = disposition.split('filename="', 1)[1].split('"', 1)[0] or filename
        return OrderExport(
            filename=filename,
            content=response.content,
            lines=int(response.headers.get("X-Order-Lines", "0")),
        )

    def impact(self) -> JSON:
        return self._json("GET", "/impact")

    def loads(self, limit: int = 100) -> list[JSON]:
        return self._json("GET", "/loads", params=self._params(limit=limit))

    def ingest(self, filename: str, content: bytes) -> JSON:
        files = {"file": (filename, content, "text/csv")}
        return self._json("POST", "/ingest", files=files)

    def llm_stats(self, fecha: date | None = None) -> JSON:
        return self._json("GET", "/llm/stats", params=self._params(fecha=fecha))
