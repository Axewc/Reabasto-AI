from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response

from reabasto.api.deps import UserDep, get_current_user, get_order_service
from reabasto.api.services.orders import OrderService

router = APIRouter(tags=["orders"], dependencies=[Depends(get_current_user)])


@router.get(
    "/orders/export",
    response_class=Response,
    responses={200: {"content": {"text/csv": {}}, "description": "SAP-style order CSV"}},
)
def export_orders(
    fecha: Annotated[date, Query()],
    user: UserDep,
    service: Annotated[OrderService, Depends(get_order_service)],
) -> Response:
    """Approved/adjusted orders for `fecha`; also written to outbox/orders_YYYYMMDD.csv."""
    export = service.export(fecha, user)
    return Response(
        content=export.csv_text,
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="{export.path.name}"',
            "X-Order-Lines": str(export.lines),
        },
    )
