
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from api.repository import check_database

from api.schemas import HealthResponse


router = APIRouter(
    tags=["System Health"]
)


@router.get(
    "/health",
    response_model=HealthResponse
)
def health_check():

    try:

        database_available = check_database()

    except Exception:

        database_available = False

    if not database_available:

        raise HTTPException(

            status_code=503,

            detail={
                "status": "UNAVAILABLE",
                "api": "RUNNING",
                "database": "DISCONNECTED"
            }
        )

    return {

        "status": "HEALTHY",

        "api": "RUNNING",

        "database": "CONNECTED",

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat()
    }
