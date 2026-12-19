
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
    prefix="/drift",
    tags=["Data Drift"]
)


@router.get("", response_model=ListResponse)
def drift_results(

    run_id: UUID | None = None,

    severity: Severity | None = None,

    feature: str | None = None,

    limit: int = Query(
        DEFAULT_PAGE_SIZE,
        ge=1,
        le=MAX_PAGE_SIZE
    ),

    offset: int = Query(0, ge=0)
):

    run_id = repo.resolve_run_id(run_id)

    return repo.get_drift_results(

        run_id=run_id,

        severity=severity,

        feature=feature,

        limit=limit,

        offset=offset
    )


@router.get(
    "/summary",
    response_model=DataResponse
)
def drift_summary(
    run_id: UUID | None = None
):

    run_id = repo.resolve_run_id(run_id)

    summary = repo.get_drift_summary(run_id)

    total = summary["total_features"]

    summary["drift_percentage"] = round(

        summary["drifted_features"]
        / total * 100

        if total else 0,

        2
    )

    return {

        "data": {

            "run_id": run_id,

            **summary
        }
    }
