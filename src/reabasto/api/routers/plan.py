from typing import Annotated

from fastapi import APIRouter, Depends

from reabasto.api.deps import UserDep, get_current_user, get_explanation_service, get_plan_service
from reabasto.api.schemas import (
    ExplainBatchRequest,
    ExplainBatchResponse,
    PlanRunRequest,
    PlanRunResponse,
)
from reabasto.api.services.explanations import ExplanationService
from reabasto.api.services.plan import PlanService

router = APIRouter(tags=["plan"], dependencies=[Depends(get_current_user)])


@router.post("/plan/run", response_model=PlanRunResponse)
def run_plan(
    body: PlanRunRequest,
    user: UserDep,
    service: Annotated[PlanService, Depends(get_plan_service)],
) -> PlanRunResponse:
    return PlanRunResponse.of(service.run(body.fecha, user, explain_limit=body.explain_limit))


@router.post("/plan/explain", response_model=ExplainBatchResponse)
def explain_batch(
    body: ExplainBatchRequest,
    user: UserDep,
    service: Annotated[ExplanationService, Depends(get_explanation_service)],
) -> ExplainBatchResponse:
    """Explain the next batch of pending proposals for a day, riskiest first."""
    return ExplainBatchResponse(**vars(service.explain_pending(body.fecha, body.limit, user)))
