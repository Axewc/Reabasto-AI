from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status

from reabasto.api.deps import UserDep, get_current_user, get_ingest_service, get_report_service
from reabasto.api.schemas import IngestResponse, LoadOut
from reabasto.api.services.ingest import IngestService
from reabasto.api.services.reports import ReportService

router = APIRouter(tags=["ingest"], dependencies=[Depends(get_current_user)])


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    responses={200: {"description": "File already received; stored result returned"}},
)
def ingest(
    file: Annotated[UploadFile, File(description="SAP-style daily sales CSV")],
    response: Response,
    user: UserDep,
    service: Annotated[IngestService, Depends(get_ingest_service)],
) -> IngestResponse:
    result = service.ingest(file.filename or "upload.csv", file.file.read(), user)
    if result.duplicate:
        response.status_code = status.HTTP_200_OK
    return IngestResponse(duplicate=result.duplicate, **LoadOut.of(result.load).model_dump())


@router.get("/loads", response_model=list[LoadOut])
def loads(
    service: Annotated[ReportService, Depends(get_report_service)],
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
) -> list[LoadOut]:
    return [LoadOut.of(load) for load in service.load_history(limit)]
