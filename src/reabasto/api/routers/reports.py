from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from reabasto.api.deps import get_current_user, get_report_service
from reabasto.api.services.reports import Impact, LLMStats, ReportService

router = APIRouter(tags=["reports"], dependencies=[Depends(get_current_user)])

ServiceDep = Annotated[ReportService, Depends(get_report_service)]


@router.get("/llm/stats", response_model=LLMStats)
def llm_stats(service: ServiceDep, fecha: Annotated[date | None, Query()] = None) -> LLMStats:
    return service.llm_stats(fecha)


@router.get("/impact", response_model=Impact)
def impact(service: ServiceDep) -> Impact:
    return service.impact()
