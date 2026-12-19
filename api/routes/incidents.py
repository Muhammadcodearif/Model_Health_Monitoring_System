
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
    prefix="/incidents",
    tags=["Incident Management"]
)


@router.get("", response_model=ListResponse)
def list_incidents(

    run_id: UUID | None = None,

    severity: Severity | None = None,

    status: str | None = None,

    limit: int = Query(
        DEFAULT_PAGE_SIZE,
        ge=1,
        le=MAX_PAGE_SIZE
    ),

    offset: int = Query(0, ge=0)
):

    if run_id is not None:

        repo.resolve_run_id(run_id)

    return repo.get_incidents(

        run_id=run_id,

        severity=severity,

        status=status.upper() if status else None,

        limit=limit,

        offset=offset
    )


@router.get(
    "/{incident_id}",
    response_model=DataResponse
)
def incident_details(incident_id: UUID):

    incident = repo.get_incident(
        incident_id
    )

    if incident is None:

        raise HTTPException(

            status_code=404,

            detail="Incident not found."
        )

    ai_reports = repo.get_ai_reports(

        incident_id=incident_id,

        limit=10
    )

    return {

        "data": {

            "incident": incident,

            "ai_reports": ai_reports["data"],

            "total_ai_reports": ai_reports["total"]
        }
    }
