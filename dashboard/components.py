
import json

import pandas as pd
import streamlit as st

from dashboard.config import (
    SEVERITY_COLORS,
    RISK_COLORS
)


def apply_custom_css():

    st.markdown(
        """
        <style>

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1500px;
        }

        [data-testid="stMetric"] {
            border: 1px solid rgba(128,128,128,0.25);
            padding: 18px;
            border-radius: 12px;
        }

        [data-testid="stMetricValue"] {
            font-size: 1.8rem;
        }

        .status-label {
            font-size: 16px;
            font-weight: 700;
            padding: 7px 14px;
            border-radius: 8px;
            display: inline-block;
        }

        </style>
        """,
        unsafe_allow_html=True
    )


def page_header(title, description):

    st.title(title)

    st.caption(description)

    st.divider()


def format_percentage(value, decimals=2):

    if value is None:
        return "N/A"

    try:

        if pd.isna(value):
            return "N/A"

        return f"{float(value) * 100:.{decimals}f}%"

    except (ValueError, TypeError):

        return "N/A"


def format_number(value, decimals=4):

    if value is None:
        return "N/A"

    try:

        if pd.isna(value):
            return "N/A"

        return f"{float(value):.{decimals}f}"

    except (ValueError, TypeError):

        return "N/A"


def status_indicator(status):

    allowed = {
        **SEVERITY_COLORS,
        **RISK_COLORS
    }

    status = str(status).upper()

    if status not in allowed:
        st.write(status)
        return

    color = allowed[status]

    st.markdown(
        f"""
        <span class="status-label"
        style="color:{color};
        border:1px solid {color};">
        {status}
        </span>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, delta=None):

    st.metric(
        label=label,
        value=value,
        delta=delta
    )


def display_table(records, columns=None):

    if not records:

        st.info("No records available.")

        return

    df = pd.DataFrame(records)

    if columns:

        available = [
            column
            for column in columns
            if column in df.columns
        ]

        df = df[available]

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


def download_csv(records, filename, key):

    if not records:
        return

    df = pd.DataFrame(records)

    csv_data = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download CSV",
        data=csv_data,
        file_name=filename,
        mime="text/csv",
        key=key
    )


def download_json(data, filename, key):

    content = json.dumps(
        data,
        indent=2,
        default=str,
        ensure_ascii=False
    )

    st.download_button(
        label="Download JSON",
        data=content,
        file_name=filename,
        mime="application/json",
        key=key
    )


def display_empty_state(message):

    st.info(message)


def display_simulation_notice():

    st.caption(
        "Experimental credit-risk monitoring platform. "
        "Production drift is artificially simulated. "
        "AI-generated conclusions require human review."
    )
