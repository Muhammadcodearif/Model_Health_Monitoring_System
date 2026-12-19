
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query

from api import repository as repo

from api.schemas import ListResponse, DataResponse

from api.config import DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE


router = APIRouter(
    prefix="/ai-insights",
    tags=["Generative AI Insights"]
)


@router.get("", response_model=ListResponse)
def list_ai_reports(

    incident_id: UUID | None = None,

    run_id: UUID | None = None,

    limit: int = Query(
        DEFAULT_PAGE_SIZE,
        ge=1,
        le=MAX_PAGE_SIZE
    ),

    offset: int = Query(0, ge=0)
):

    if run_id is not None:

        repo.resolve_run_id(run_id)

    return repo.get_ai_reports(

        incident_id=incident_id,

        run_id=run_id,

        limit=limit,

        offset=offset
    )


@router.get(
    "/latest",
    response_model=DataResponse
)
def latest_ai_report(
    run_id: UUID | None = None
):

    run_id = repo.resolve_run_id(run_id)

    report = repo.get_latest_ai_report(run_id)

    if report is None:

        raise HTTPException(

            status_code=404,

            detail=(
                "No AI report available "
                "for this monitoring run."
            )
        )

    return {
        "data": report
    }


@router.get(
    "/{report_id}",
    response_model=DataResponse
)
def ai_report_details(report_id: UUID):

    report = repo.get_ai_report(report_id)

    if report is None:

        raise HTTPException(

            status_code=404,

            detail="AI report not found."
        )

    return {
        "data": report
    }
