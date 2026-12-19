"""Composition root: builds services from Settings and exposes them as FastAPI dependencies.

Every port can be replaced in two ways: pass an instance to `create_app(...)`, or use
`app.dependency_overrides[get_x] = ...`. Production implementations are built lazily on
first use, so the API starts (and /health, /ingest, /proposals work) before the model,
policy and LLM layers are wired in.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Header, Request

from reabasto.api.services.errors import IntegrationUnavailableError, ServiceError
from reabasto.api.services.explanations import ExplanationService
from reabasto.api.services.ingest import IngestService
from reabasto.api.services.master_data import MasterData, load_master_data
from reabasto.api.services.orders import OrderService
from reabasto.api.services.plan import PlanService, ProposeFn
from reabasto.api.services.proposals import ProposalService
from reabasto.api.services.reports import ReportService
from reabasto.config import ROOT, Settings, load_assumptions
from reabasto.domain import DemandForecaster, Explainer, InventorySource
from reabasto.store.db import connect, utc_now
from reabasto.store.inventory import StoreInventorySource

InventoryFactory = Callable[[sqlite3.Connection, MasterData], InventorySource]


class UnauthorizedError(ServiceError):
    status_code = 401


# --- production builders (lazy imports = integration points) --------------------------


def build_master_data(settings: Settings) -> MasterData:
    clean_dir = settings.data_dir / "clean"
    try:
        return load_master_data(clean_dir, load_assumptions())
    except FileNotFoundError as exc:
        raise IntegrationUnavailableError(
            f"Faltan los datos maestros en {clean_dir} (stores.parquet, items.parquet)."
        ) from exc


def build_forecaster(settings: Settings) -> DemandForecaster:
    # INTEGRATION POINT (models layer): MLflow @champion forecaster.
    try:
        from reabasto.models import ChampionForecaster  # type: ignore[attr-defined]
    except ImportError as exc:
        raise IntegrationUnavailableError(
            "El pronosticador (reabasto.models.ChampionForecaster) aún no está integrado."
        ) from exc
    return ChampionForecaster(settings)


def build_propose(settings: Settings) -> ProposeFn:
    # INTEGRATION POINT (policy layer): order-up-to proposal builder.
    try:
        from reabasto.policy import build_proposal
    except ImportError as exc:
        raise IntegrationUnavailableError(
            "La política (reabasto.policy.build_proposal) aún no está integrada."
        ) from exc
    return build_proposal


def build_explainer(settings: Settings) -> Explainer:
    # INTEGRATION POINT (LLM layer): client + numeric guardrail + retry + fallback.
    try:
        from reabasto.llm import get_explainer
    except ImportError as exc:
        raise IntegrationUnavailableError(
            "El explicador (reabasto.llm.ExplanationService) aún no está integrado."
        ) from exc
    return get_explainer(settings)


def resolve_db_path(settings: Settings) -> Path:
    path = Path(settings.sqlite_path)
    return path if path.is_absolute() else ROOT / path


def default_outbox_dir(settings: Settings) -> Path:
    return settings.outbox_dir


# --- container ------------------------------------------------------------------------


@dataclass
class Container:
    """Per-app holder of settings and ports. Overrides win; defaults are built once."""

    settings: Settings
    db_path: Path
    outbox_dir: Path
    clock: Callable[[], datetime] = utc_now
    inventory_factory: InventoryFactory | None = None
    _master_data: MasterData | None = None
    _forecaster: DemandForecaster | None = None
    _propose: ProposeFn | None = None
    _explainer: Explainer | None = None

    @property
    def data_dir(self) -> Path:
        return self.settings.data_dir

    def master_data(self) -> MasterData:
        if self._master_data is None:
            self._master_data = build_master_data(self.settings)
        return self._master_data

    def forecaster(self) -> DemandForecaster:
        if self._forecaster is None:
            self._forecaster = build_forecaster(self.settings)
        return self._forecaster

    def propose(self) -> ProposeFn:
        if self._propose is None:
            self._propose = build_propose(self.settings)
        return self._propose

    def explainer(self) -> Explainer:
        if self._explainer is None:
            self._explainer = build_explainer(self.settings)
        return self._explainer


# --- FastAPI providers ----------------------------------------------------------------


def get_container(request: Request) -> Container:
    return request.app.state.container


ContainerDep = Annotated[Container, Depends(get_container)]


def get_settings(container: ContainerDep) -> Settings:
    return container.settings


def get_clock(container: ContainerDep) -> Callable[[], datetime]:
    return container.clock


def get_conn(container: ContainerDep) -> Iterator[sqlite3.Connection]:
    conn = connect(container.db_path)
    try:
        yield conn
    finally:
        conn.close()


def get_current_user(
    settings: Annotated[Settings, Depends(get_settings)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> str:
    if not x_api_key:
        raise UnauthorizedError("Falta el header X-API-Key.")
    user = settings.api_users().get(x_api_key)
    if user is None:
        raise UnauthorizedError("X-API-Key no reconocida.")
    return user


ConnDep = Annotated[sqlite3.Connection, Depends(get_conn)]
ClockDep = Annotated[Callable[[], datetime], Depends(get_clock)]
UserDep = Annotated[str, Depends(get_current_user)]


def get_master_data(container: ContainerDep) -> MasterData:
    return container.master_data()


def get_forecaster(container: ContainerDep) -> DemandForecaster:
    return container.forecaster()


def get_propose(container: ContainerDep) -> ProposeFn:
    return container.propose()


def get_explainer(container: ContainerDep) -> Explainer:
    return container.explainer()


MasterDep = Annotated[MasterData, Depends(get_master_data)]


def get_inventory(conn: ConnDep, master: MasterDep, container: ContainerDep) -> InventorySource:
    if container.inventory_factory is not None:
        return container.inventory_factory(conn, master)
    return StoreInventorySource(conn, lead_time=master.lead_time)


def get_ingest_service(
    conn: ConnDep, master: MasterDep, container: ContainerDep, clock: ClockDep
) -> IngestService:
    return IngestService(conn, master, container.data_dir / "ingested", clock)


def get_explanation_service(
    conn: ConnDep,
    explainer: Annotated[Explainer, Depends(get_explainer)],
    clock: ClockDep,
) -> ExplanationService:
    return ExplanationService(conn, explainer=explainer, clock=clock)


def get_plan_service(
    conn: ConnDep,
    forecaster: Annotated[DemandForecaster, Depends(get_forecaster)],
    inventory: Annotated[InventorySource, Depends(get_inventory)],
    propose: Annotated[ProposeFn, Depends(get_propose)],
    explanations: Annotated[ExplanationService, Depends(get_explanation_service)],
    master: MasterDep,
    clock: ClockDep,
    container: ContainerDep,
) -> PlanService:
    limit = container.settings.plan_explain_limit
    return PlanService(
        conn,
        forecaster=forecaster,
        inventory=inventory,
        propose=propose,
        explanations=explanations,
        master_data=master,
        clock=clock,
        explain_limit=None if limit < 0 else limit,
    )


def get_proposal_service(conn: ConnDep, clock: ClockDep) -> ProposalService:
    return ProposalService(conn, clock)


def get_order_service(conn: ConnDep, container: ContainerDep, clock: ClockDep) -> OrderService:
    return OrderService(conn, container.outbox_dir, clock)


def get_report_service(conn: ConnDep, container: ContainerDep) -> ReportService:
    return ReportService(conn, container.data_dir / "results")
