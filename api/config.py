
import os

from pathlib import Path
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


API_TITLE = "GenAI ML Model Monitoring API"

API_VERSION = "1.0.0"

API_DESCRIPTION = """
REST API for the GenAI-Powered ML Data Drift
and Model Monitoring Platform.

Provides access to:

- Model information
- Data drift results
- Model performance metrics
- Prediction drift
- Monitoring alerts
- Historical incidents
- GenAI analysis reports
- Dashboard statistics
"""


API_HOST = os.getenv(
    "API_HOST",
    "127.0.0.1"
)

API_PORT = int(
    os.getenv("API_PORT", "8000")
)


DEFAULT_PAGE_SIZE = 100

MAX_PAGE_SIZE = 500


CORS_ORIGINS = [

    origin.strip()

    for origin in os.getenv(

        "CORS_ORIGINS",

        "http://localhost:8501,"
        "http://127.0.0.1:8501"

    ).split(",")

    if origin.strip()
]
