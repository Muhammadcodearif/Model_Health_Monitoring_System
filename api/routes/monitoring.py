
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query

from api import repository as repo

from api.schemas import (
    Severity,
    ListResponse,
    DataResponse
)

from api.config import DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE


router = APIRouter(
    prefix="/monitoring-runs",
    tags=["Monitoring History"]
)


@router.get("", response_model=ListResponse)
def monitoring_history(

    severity: Severity | None = None,

    limit: int = Query(
        DEFAULT_PAGE_SIZE,
        ge=1,
        le=MAX_PAGE_SIZE
    ),

    offset: int = Query(0, ge=0)
):

    return repo.get_monitoring_runs(

        severity=severity,

        limit=limit,

        offset=offset
    )


@router.get(
    "/latest",
    response_model=DataResponse
)
def latest_monitoring_run():

    run = repo.get_latest_run()

    if run is None:

        raise HTTPException(

            status_code=404,

            detail="No monitoring runs available."
        )

    return {
        "data": run
    }


@router.get(
    "/{run_id}",
    response_model=DataResponse
)
def monitoring_run_details(run_id: UUID):

    run = repo.get_monitoring_run(run_id)

    if run is None:

        raise HTTPException(

            status_code=404,

            detail="Monitoring run not found."
        )

    return {
        "data": run
    }
