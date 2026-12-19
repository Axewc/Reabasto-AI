from typing import Annotated

from fastapi import APIRouter, Depends

from reabasto.api.deps import UserDep, get_current_user, get_plan_service
from reabasto.api.schemas import PlanRunRequest, PlanRunResponse
from reabasto.api.services.plan import PlanService

router = APIRouter(tags=["plan"], dependencies=[Depends(get_current_user)])


@router.post("/plan/run", response_model=PlanRunResponse)
def run_plan(
    body: PlanRunRequest,
    user: UserDep,
    service: Annotated[PlanService, Depends(get_plan_service)],
) -> PlanRunResponse:
    return PlanRunResponse.of(service.run(body.fecha, user))
