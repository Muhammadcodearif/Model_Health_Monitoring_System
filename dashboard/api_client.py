
import requests
import streamlit as st

from dashboard.config import (
    API_BASE_URL,
    API_TIMEOUT,
    CACHE_TTL,
    PAGE_SIZE
)


class APIError(Exception):
    pass


@st.cache_data(ttl=CACHE_TTL, show_spinner=False)
def api_get(endpoint, params=None):

    url = f"{API_BASE_URL}/{endpoint.lstrip('/')}"

    try:

        response = requests.get(
            url,
            params=params,
            timeout=API_TIMEOUT
        )

        response.raise_for_status()

        return response.json()

    except requests.ConnectionError as error:

        raise APIError(
            "Unable to connect to FastAPI. "
            "Make sure the backend is running."
        ) from error

    except requests.Timeout as error:

        raise APIError(
            "The API request timed out."
        ) from error

    except requests.HTTPError as error:

        status = response.status_code

        try:
            details = response.json().get(
                "detail",
                "API request failed."
            )
        except ValueError:
            details = "Invalid API response."

        raise APIError(
            f"HTTP {status}: {details}"
        ) from error

    except ValueError as error:

        raise APIError(
            "The API returned invalid JSON."
        ) from error

    except requests.RequestException as error:

        raise APIError(
            "An unexpected API request error occurred."
        ) from error


def fetch_all(endpoint, params=None):

    parameters = dict(params or {})

    offset = 0
    records = []

    while True:

        result = api_get(
            endpoint,
            {
                **parameters,
                "limit": PAGE_SIZE,
                "offset": offset
            }
        )

        batch = result.get("data", [])

        if not isinstance(batch, list):
            raise APIError(
                "Expected a paginated list response."
            )

        records.extend(batch)

        total = result.get("total", len(records))

        if not batch or len(records) >= total:
            break

        offset += len(batch)

    return records


def get_health():
    return api_get("/health")


def get_models():
    return fetch_all("/models")


def get_monitoring_runs():
    return fetch_all("/monitoring-runs")


def get_dashboard_summary(run_id=None):

    params = {"run_id": run_id} if run_id else {}

    return api_get(
        "/dashboard-summary",
        params
    )["data"]


def get_drift(run_id):

    return fetch_all(
        "/drift",
        {"run_id": run_id}
    )


def get_performance(run_id):

    return fetch_all(
        "/model-performance",
        {"run_id": run_id}
    )


def get_prediction_drift(run_id):

    return fetch_all(
        "/prediction-drift",
        {"run_id": run_id}
    )


def get_alerts(run_id):

    return fetch_all(
        "/alerts",
        {"run_id": run_id}
    )


def get_incidents(run_id=None):

    params = {"run_id": run_id} if run_id else {}

    return fetch_all(
        "/incidents",
        params
    )


def get_incident_details(incident_id):

    return api_get(
        f"/incidents/{incident_id}"
    )["data"]


def get_ai_reports(run_id=None, incident_id=None):

    params = {}

    if run_id:
        params["run_id"] = run_id

    if incident_id:
        params["incident_id"] = incident_id

    return fetch_all(
        "/ai-insights",
        params
    )


def clear_cache():

    st.cache_data.clear()
