"""FastAPI app factory. Run with `make api` (uvicorn --factory)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from reabasto.api.deps import (
    Container,
    InventoryFactory,
    default_outbox_dir,
    resolve_db_path,
)
from reabasto.api.routers import health, ingest, orders, plan, proposals, reports
from reabasto.api.services.errors import ServiceError
from reabasto.api.services.master_data import MasterData
from reabasto.api.services.plan import ProposeFn
from reabasto.config import Settings
from reabasto.domain import DemandForecaster, Explainer
from reabasto.store.db import init_db, utc_now


async def _service_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ServiceError)
    headers = {"WWW-Authenticate": "APIKey"} if exc.status_code == 401 else None
    return JSONResponse({"detail": exc.message}, status_code=exc.status_code, headers=headers)


def create_app(
    settings: Settings | None = None,
    *,
    master_data: MasterData | None = None,
    forecaster: DemandForecaster | None = None,
    propose: ProposeFn | None = None,
    explainer: Explainer | None = None,
    inventory_factory: InventoryFactory | None = None,
    outbox_dir: Path | None = None,
    db_path: Path | None = None,
    clock: Callable[[], datetime] = utc_now,
) -> FastAPI:
    """Build the API. Ports left as None get their production implementation lazily."""
    settings = settings or Settings()
    container = Container(
        settings=settings,
        db_path=db_path or resolve_db_path(settings),
        outbox_dir=outbox_dir or default_outbox_dir(settings),
        clock=clock,
        inventory_factory=inventory_factory,
        _master_data=master_data,
        _forecaster=forecaster,
        _propose=propose,
        _explainer=explainer,
    )
    init_db(container.db_path)

    app = FastAPI(
        title="Reabasto AI",
        version="0.1.0",
        description="Replenishment proposals with human approval and an audit trail.",
    )
    app.state.container = container
    app.add_exception_handler(ServiceError, _service_error)
    for module in (health, ingest, plan, proposals, orders, reports):
        app.include_router(module.router)
    return app
