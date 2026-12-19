
from typing import Any, Literal

from pydantic import BaseModel


Severity = Literal[
    "NORMAL",
    "WARNING",
    "CRITICAL"
]


class HealthResponse(BaseModel):

    status: str

    api: str

    database: str

    timestamp: str


class ListResponse(BaseModel):

    status: str = "SUCCESS"

    count: int

    total: int

    limit: int

    offset: int

    data: list[dict[str, Any]]


class DataResponse(BaseModel):

    status: str = "SUCCESS"

    data: dict[str, Any]
