
from uuid import UUID

from typing import Literal

from fastapi import APIRouter, Query

from api import repository as repo

from api.schemas import Severity, ListResponse

from api.config import DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE


router = APIRouter(
    tags=["Model Performance"]
)


Dataset = Literal[
    "validation",
    "original_production",
    "drifted_production"
]


@router.get(
    "/model-performance",
    response_model=ListResponse
)
def model_performance(

    run_id: UUID | None = None,

    dataset: Dataset | None = None,

    limit: int = Query(
        DEFAULT_PAGE_SIZE,
        ge=1,
        le=MAX_PAGE_SIZE
    ),

    offset: int = Query(0, ge=0)
):

    run_id = repo.resolve_run_id(run_id)

    return repo.get_performance_metrics(

        run_id=run_id,

        dataset=dataset,

        limit=limit,

        offset=offset
    )


@router.get(
    "/prediction-drift",
    response_model=ListResponse
)
def prediction_drift(

    run_id: UUID | None = None,

    severity: Severity | None = None,

    limit: int = Query(
        DEFAULT_PAGE_SIZE,
        ge=1,
        le=MAX_PAGE_SIZE
    ),

    offset: int = Query(0, ge=0)
):

    run_id = repo.resolve_run_id(run_id)

    return repo.get_prediction_drift(

        run_id=run_id,

        severity=severity,

        limit=limit,

        offset=offset
    )
