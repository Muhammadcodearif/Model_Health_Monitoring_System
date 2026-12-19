
from uuid import UUID

from fastapi import APIRouter

from api import repository as repo

from api.schemas import DataResponse


router = APIRouter(
    tags=["Dashboard"]
)


@router.get(
    "/dashboard-summary",
    response_model=DataResponse
)
def dashboard_summary(
    run_id: UUID | None = None
):

    return {

        "data": repo.get_dashboard_summary(
            run_id=run_id
        )
    }
