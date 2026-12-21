from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from reabasto.api.deps import (
    UserDep,
    get_current_user,
    get_explanation_service,
    get_proposal_service,
)
from reabasto.api.schemas import DecisionRequest, ProposalOut
from reabasto.api.services.explanations import ExplanationService
from reabasto.api.services.proposals import ProposalService
from reabasto.store.records import ProposalStatus

router = APIRouter(tags=["proposals"], dependencies=[Depends(get_current_user)])

ServiceDep = Annotated[ProposalService, Depends(get_proposal_service)]


@router.get("/proposals", response_model=list[ProposalOut])
def list_proposals(
    service: ServiceDep,
    fecha: Annotated[date | None, Query()] = None,
    status: Annotated[ProposalStatus | None, Query()] = None,
) -> list[ProposalOut]:
    return [ProposalOut.of(v) for v in service.list(fecha=fecha, status=status)]


@router.get("/proposals/{proposal_id}", response_model=ProposalOut)
def get_proposal(proposal_id: int, service: ServiceDep) -> ProposalOut:
    return ProposalOut.of(service.get(proposal_id))


@router.post("/proposals/{proposal_id}/decision", response_model=ProposalOut)
def decide(
    proposal_id: int, body: DecisionRequest, user: UserDep, service: ServiceDep
) -> ProposalOut:
    view = service.decide(proposal_id, body.action, body.cantidad, body.comentario, user)
    return ProposalOut.of(view)


@router.post("/proposals/{proposal_id}/explain", response_model=ProposalOut)
def explain(
    proposal_id: int,
    user: UserDep,
    explanations: Annotated[ExplanationService, Depends(get_explanation_service)],
    service: ServiceDep,
) -> ProposalOut:
    """Explain (or re-explain) one proposal on demand."""
    explanations.explain_one(proposal_id, user)
    return ProposalOut.of(service.get(proposal_id))
