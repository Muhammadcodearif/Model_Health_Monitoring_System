
from fastapi import APIRouter, HTTPException, Query

from api import repository as repo

from api.schemas import ListResponse, DataResponse

from api.config import DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE


router = APIRouter(
    prefix="/models",
    tags=["Models"]
)


@router.get("", response_model=ListResponse)
def list_models(

    limit: int = Query(
        DEFAULT_PAGE_SIZE,
        ge=1,
        le=MAX_PAGE_SIZE
    ),

    offset: int = Query(0, ge=0)
):

    return repo.get_models(
        limit=limit,
        offset=offset
    )


@router.get(
    "/{model_id}",
    response_model=DataResponse
)
def model_details(model_id: int):

    model = repo.get_model(model_id)

    if model is None:

        raise HTTPException(
            status_code=404,
            detail="Model not found."
        )

    return {
        "data": model
    }
