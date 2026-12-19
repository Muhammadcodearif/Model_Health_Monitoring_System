
import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from fastapi.responses import JSONResponse

from fastapi.middleware.cors import CORSMiddleware

from sqlalchemy.exc import SQLAlchemyError

from scripts.database import engine

from api.config import (

    API_TITLE,

    API_VERSION,

    API_DESCRIPTION,

    API_HOST,

    API_PORT,

    CORS_ORIGINS
)

from api.routes import (

    health,

    models,

    drift,

    performance,

    alerts,

    incidents,

    insights,

    monitoring,

    dashboard
)


# ============================================================
# 1. LOGGING
# ============================================================

logging.basicConfig(

    level=logging.INFO,

    format=(
        "%(asctime)s - "
        "%(levelname)s - "
        "%(message)s"
    )
)

logger = logging.getLogger(
    "monitoring_api"
)


# ============================================================
# 2. APPLICATION LIFECYCLE
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info(
        "Starting ML Monitoring API."
    )

    yield

    engine.dispose()

    logger.info(
        "Database connections closed."
    )


# ============================================================
# 3. INITIALIZE FASTAPI
# ============================================================

app = FastAPI(

    title=API_TITLE,

    version=API_VERSION,

    description=API_DESCRIPTION,

    lifespan=lifespan,

    docs_url="/docs",

    redoc_url="/redoc"
)


# ============================================================
# 4. CORS CONFIGURATION
# ============================================================

app.add_middleware(

    CORSMiddleware,

    allow_origins=CORS_ORIGINS,

    allow_credentials=False,

    allow_methods=["GET"],

    allow_headers=["*"]
)


# ============================================================
# 5. DATABASE EXCEPTION HANDLER
# ============================================================

@app.exception_handler(SQLAlchemyError)
async def database_exception_handler(

    request: Request,

    error: SQLAlchemyError
):

    logger.error(

        "Database operation failed: %s",

        type(error).__name__
    )

    return JSONResponse(

        status_code=503,

        content={

            "status": "FAILED",

            "message": (
                "Database operation failed."
            )
        }
    )


# ============================================================
# 6. GENERAL EXCEPTION HANDLER
# ============================================================

@app.exception_handler(Exception)
async def general_exception_handler(

    request: Request,

    error: Exception
):

    logger.error(

        "Unexpected API error: %s",

        type(error).__name__
    )

    return JSONResponse(

        status_code=500,

        content={

            "status": "FAILED",

            "message": (
                "Internal server error."
            )
        }
    )


# ============================================================
# 7. REGISTER ROUTERS
# ============================================================

app.include_router(health.router)

app.include_router(models.router)

app.include_router(drift.router)

app.include_router(performance.router)

app.include_router(alerts.router)

app.include_router(incidents.router)

app.include_router(insights.router)

app.include_router(monitoring.router)

app.include_router(dashboard.router)


# ============================================================
# 8. ROOT ENDPOINT
# ============================================================

@app.get("/", tags=["API Information"])
def root():

    return {

        "status": "RUNNING",

        "project": API_TITLE,

        "version": API_VERSION,

        "description": (
            "GenAI-Powered ML Data Drift "
            "and Model Monitoring Platform"
        ),

        "documentation": "/docs",

        "health_check": "/health",

        "dashboard": "/dashboard-summary"
    }


# ============================================================
# 9. START SERVER
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(

        "api.main:app",

        host=API_HOST,

        port=API_PORT,

        reload=True
    )
