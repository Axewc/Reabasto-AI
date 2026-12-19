from fastapi import APIRouter

from reabasto.api.deps import ConnDep
from reabasto.api.schemas import HealthOut
from reabasto.store.db import schema_version

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthOut)
def health(conn: ConnDep) -> HealthOut:
    """Public liveness check; also proves the database answers."""
    return HealthOut(status="ok", schema_version=schema_version(conn))
