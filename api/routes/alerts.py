
from uuid import UUID

from fastapi import APIRouter, Query

from api import repository as repo

from api.schemas import (
    Severity,
    ListResponse,
    DataResponse
)

from api.config import DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE


router = APIRouter(
    prefix="/alerts",
    tags=["Monitoring Alerts"]
)


@router.get("", response_model=ListResponse)
def list_alerts(

    run_id: UUID | None = None,

    severity: Severity | None = None,

    category: str | None = None,

    status: str | None = None,

    limit: int = Query(
        DEFAULT_PAGE_SIZE,
        ge=1,
        le=MAX_PAGE_SIZE
    ),

    offset: int = Query(0, ge=0)
):

    run_id = repo.resolve_run_id(run_id)

    return repo.get_alerts(

        run_id=run_id,

        severity=severity,

        category=category,

        status=status.upper() if status else None,

        limit=limit,

        offset=offset
    )


@router.get(
    "/summary",
    response_model=DataResponse
)
def alert_summary(
    run_id: UUID | None = None
):

    run_id = repo.resolve_run_id(run_id)

    return {

        "data": {

            "run_id": run_id,

            **repo.get_alert_summary(run_id)
        }
    }
