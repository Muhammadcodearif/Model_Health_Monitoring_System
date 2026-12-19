
import sys
from pathlib import Path

import streamlit as st


# Ensure project modules are importable when
# Streamlit executes this file directly.

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:

    sys.path.insert(
        0,
        str(BASE_DIR)
    )


from dashboard.config import (
    APP_TITLE,
    APP_ICON,
    API_BASE_URL,
    NAVIGATION
)

from dashboard import api_client as api

from dashboard.components import (
    apply_custom_css,
    display_simulation_notice,
    download_json
)

from dashboard.views import (
    overview_page,
    drift_page,
    performance_page,
    prediction_drift_page,
    alerts_page,
    incidents_page,
    genai_page,
    history_page
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(

    page_title=APP_TITLE,

    page_icon=APP_ICON,

    layout="wide",

    initial_sidebar_state="expanded"
)

apply_custom_css()


# ============================================================
# 2. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📊 ML Monitor")

    st.caption(
        "GenAI-Powered Model Observability"
    )

    st.divider()

    selected_page = st.radio(

        "Navigation",

        NAVIGATION,

        label_visibility="collapsed"
    )

    st.divider()

    st.subheader("System Connection")

    st.caption(API_BASE_URL)

    if st.button(
        "🔄 Refresh Data",
        use_container_width=True
    ):

        api.clear_cache()

        st.rerun()


# ============================================================
# 3. API HEALTH CHECK
# ============================================================

try:

    health = api.get_health()

    if health.get("database") != "CONNECTED":

        st.error(
            "PostgreSQL database is unavailable."
        )

        st.stop()

    st.sidebar.success(
        "FastAPI Connected"
    )

    st.sidebar.success(
        "PostgreSQL Connected"
    )

except api.APIError as error:

    st.sidebar.error(
        "Backend Disconnected"
    )

    st.error(str(error))

    st.code(
        "python -m api.main",
        language="powershell"
    )

    st.info(
        "Start the FastAPI backend in another terminal, "
        "then click Refresh Data."
    )

    st.stop()


# ============================================================
# 4. MONITORING RUN SELECTION
# ============================================================

try:

    runs = api.get_monitoring_runs()

except api.APIError as error:

    st.error(str(error))

    st.stop()


if not runs:

    st.warning(
        "No monitoring runs found in PostgreSQL."
    )

    st.code(
        "python scripts/store_results.py",
        language="powershell"
    )

    st.stop()


run_map = {

    str(run["run_id"]): run

    for run in runs
}


def format_run_label(run_id):

    run = run_map[run_id]

    timestamp = str(
        run.get("monitored_at", "")
    )[:19].replace("T", " ")

    severity = run.get(
        "overall_status", "UNKNOWN"
    )

    return f"{timestamp} | {severity}"


with st.sidebar:

    st.divider()

    st.subheader("Monitoring Run")

    selected_run_id = st.selectbox(

        "Select monitoring execution",

        options=list(run_map.keys()),

        format_func=format_run_label
    )

    st.caption(
        f"Run ID: {selected_run_id}"
    )

    st.caption(
        f"Available runs: {len(runs)}"
    )


# ============================================================
# 5. LOAD DASHBOARD SUMMARY
# ============================================================

try:

    summary = api.get_dashboard_summary(
        selected_run_id
    )

except api.APIError as error:

    st.error(str(error))

    st.stop()


with st.sidebar:

    model = summary.get("model") or {}

    st.divider()

    st.subheader("Model Information")

    st.write(
        "**Model:**",
        model.get("model_name", "N/A")
    )

    threshold = model.get("threshold")

    if threshold is not None:

        st.write(
            "**Threshold:**",
            round(threshold, 4)
        )

    st.write(
        "**Status:**",
        summary.get("overall_status")
    )

    download_json(

        summary,

        f"monitoring_run_{selected_run_id}.json",

        "sidebar_summary_download"
    )

    st.divider()

    st.caption(
        "GenAI ML Data Drift & "
        "Model Monitoring Platform"
    )

    st.caption(
        "Experimental monitoring system"
    )


# ============================================================
# 6. PAGE ROUTING
# ============================================================

try:

    if selected_page == "Overview":

        overview_page(summary)

    elif selected_page == "Data Drift":

        drift_page(
            selected_run_id,
            summary
        )

    elif selected_page == "Model Performance":

        performance_page(
            selected_run_id
        )

    elif selected_page == "Prediction Drift":

        prediction_drift_page(
            selected_run_id,
            summary
        )

    elif selected_page == "Alerts":

        alerts_page(
            selected_run_id
        )

    elif selected_page == "Incidents":

        incidents_page(
            selected_run_id
        )

    elif selected_page == "GenAI Insights":

        genai_page(
            selected_run_id
        )

    elif selected_page == "Monitoring History":

        history_page(runs)

except api.APIError as error:

    st.error(
        f"Unable to load dashboard data: {error}"
    )


# ============================================================
# 7. FOOTER
# ============================================================

st.divider()

display_simulation_notice()
