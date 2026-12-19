
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from dashboard import api_client as api

from dashboard.config import (
    SEVERITY_COLORS,
    DATASET_LABELS,
    PERFORMANCE_METRICS
)

from dashboard.components import (
    page_header,
    format_percentage,
    format_number,
    status_indicator,
    metric_card,
    display_table,
    download_csv,
    download_json,
    display_empty_state
)


# ============================================================
# 1. EXECUTIVE OVERVIEW
# ============================================================

def overview_page(summary):

    page_header(
        "Monitoring Overview",
        "Executive summary of model health and detected risks."
    )

    model = summary.get("model") or {}

    drift = summary.get("drift_summary") or {}

    alerts = summary.get("alert_summary") or {}

    ai_report = summary.get("ai_insights") or {}

    full_report = ai_report.get("full_report") or {}

    performance = summary.get(
        "performance_metrics", []
    )

    performance_map = {
        row["dataset"]: row
        for row in performance
    }

    validation = performance_map.get(
        "validation", {}
    )

    original = performance_map.get(
        "original_production", {}
    )

    drifted = performance_map.get(
        "drifted_production", {}
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        metric_card(
            "Active Model",
            model.get("model_name", "N/A")
        )

    with col2:

        st.caption("System Status")

        status_indicator(
            summary.get("overall_status", "UNKNOWN")
        )

    with col3:

        metric_card(
            "Validation Accuracy",
            format_percentage(
                validation.get("accuracy")
            )
        )

    with col4:

        st.caption("AI Risk Level")

        status_indicator(
            full_report.get("risk_level", "N/A")
        )

    st.write("")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Monitored Features",
        drift.get("total_features", 0)
    )

    c2.metric(
        "Drifted Features",
        drift.get("drifted_features", 0)
    )

    c3.metric(
        "Critical Alerts",
        alerts.get("critical_alerts", 0)
    )

    c4.metric(
        "Warning Alerts",
        alerts.get("warning_alerts", 0)
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Feature Drift Distribution")

        drift_df = pd.DataFrame({

            "Severity": [
                "NORMAL",
                "WARNING",
                "CRITICAL"
            ],

            "Features": [
                drift.get("normal_features", 0),
                drift.get("warning_features", 0),
                drift.get("critical_features", 0)
            ]
        })

        if drift_df["Features"].sum() > 0:

            fig = px.pie(
                drift_df,
                names="Severity",
                values="Features",
                hole=0.65,
                color="Severity",
                color_discrete_map=SEVERITY_COLORS
            )

            fig.update_layout(
                margin=dict(t=20, b=20)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info("No feature drift records.")

    with right:

        st.subheader("Model Performance")

        comparison = []

        for dataset, row in [
            ("Original", original),
            ("Drifted", drifted)
        ]:

            for metric, label in [
                ("accuracy", "Accuracy"),
                ("recall", "Recall"),
                ("f1_score", "F1 Score"),
                ("roc_auc", "ROC-AUC")
            ]:

                value = row.get(metric)

                if value is not None:

                    comparison.append({
                        "Dataset": dataset,
                        "Metric": label,
                        "Value": value
                    })

        if comparison:

            fig = px.bar(
                pd.DataFrame(comparison),
                x="Metric",
                y="Value",
                color="Dataset",
                barmode="group"
            )

            fig.update_yaxes(
                range=[0, 1],
                tickformat=".0%"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info("Performance labels unavailable.")

    st.subheader("Latest AI Analysis")

    if full_report:

        analysis = full_report.get("analysis", {})

        st.write(
            analysis.get(
                "incident_summary",
                "No summary available."
            )
        )

        retraining = analysis.get(
            "retraining_assessment", {}
        )

        st.write(
            "**Retraining assessment:**",
            retraining.get("recommendation", "N/A")
        )

        st.caption(
            "AI-generated analysis — not a verified root cause."
        )

    else:

        st.info(
            "No AI analysis available for this monitoring run."
        )

    st.subheader("System Statistics")

    stats = summary.get(
        "system_statistics", {}
    )

    cols = st.columns(4)

    cols[0].metric(
        "Registered Models",
        stats.get("total_models", 0)
    )

    cols[1].metric(
        "Monitoring Runs",
        stats.get("total_monitoring_runs", 0)
    )

    cols[2].metric(
        "Total Incidents",
        stats.get("total_incidents", 0)
    )

    cols[3].metric(
        "AI Reports",
        stats.get("total_ai_reports", 0)
    )


# ============================================================
# 2. DATA DRIFT PAGE
# ============================================================

def drift_page(run_id, summary):

    page_header(
        "Data Drift Analysis",
        "Monitor feature distributions using PSI and JSD."
    )

    records = api.get_drift(run_id)

    if not records:

        display_empty_state(
            "No drift results available."
        )

        return

    df = pd.DataFrame(records)

    drift_summary = summary.get(
        "drift_summary", {}
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Features",
        drift_summary.get("total_features", 0)
    )

    c2.metric(
        "Drift Percentage",
        f"{drift_summary.get('drift_percentage', 0):.2f}%"
    )

    c3.metric(
        "Average PSI",
        format_number(
            drift_summary.get("average_psi")
        )
    )

    c4.metric(
        "Maximum PSI",
        format_number(
            drift_summary.get("maximum_psi")
        )
    )

    severity_filter = st.multiselect(
        "Filter severity",
        ["NORMAL", "WARNING", "CRITICAL"],
        default=["NORMAL", "WARNING", "CRITICAL"]
    )

    filtered = df[
        df["severity"].isin(severity_filter)
    ].copy()

    if filtered.empty:

        st.info("No matching features.")

        return

    st.subheader("Population Stability Index")

    psi_df = filtered.sort_values(
        "psi",
        ascending=True
    )

    fig = px.bar(
        psi_df,
        x="psi",
        y="feature",
        color="severity",
        orientation="h",
        color_discrete_map=SEVERITY_COLORS,
        hover_data=["jsd"]
    )

    fig.add_vline(
        x=0.10,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text="Warning"
    )

    fig.add_vline(
        x=0.25,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text="Critical"
    )

    fig.update_layout(
        height=max(450, len(psi_df) * 27),
        yaxis_title="Feature",
        xaxis_title="PSI"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Jensen-Shannon Divergence")

    jsd_df = filtered.sort_values(
        "jsd",
        ascending=True
    )

    fig = px.bar(
        jsd_df,
        x="jsd",
        y="feature",
        color="severity",
        orientation="h",
        color_discrete_map=SEVERITY_COLORS
    )

    fig.add_vline(
        x=0.05,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text="Warning"
    )

    fig.add_vline(
        x=0.10,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text="Critical"
    )

    fig.update_layout(
        height=max(450, len(jsd_df) * 27)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Feature Drift Relationship")

    fig = px.scatter(
        filtered,
        x="psi",
        y="jsd",
        color="severity",
        hover_name="feature",
        color_discrete_map=SEVERITY_COLORS
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Individual Feature Analysis")

    selected_feature = st.selectbox(
        "Select feature",
        filtered["feature"].tolist()
    )

    row = filtered[
        filtered["feature"] == selected_feature
    ].iloc[0]

    details = row.get("details") or {}

    if not isinstance(details, dict):
        details = {}

    a, b, c = st.columns(3)

    a.metric(
        "PSI",
        format_number(row.get("psi"))
    )

    b.metric(
        "JSD",
        format_number(row.get("jsd"))
    )

    with c:

        st.caption("Severity")

        status_indicator(row["severity"])

    reference_mean = details.get(
        "reference_mean"
    )

    production_mean = details.get(
        "production_mean"
    )

    if (
        reference_mean is not None
        and production_mean is not None
    ):

        mean_df = pd.DataFrame({

            "Dataset": [
                "Reference",
                "Production"
            ],

            "Mean": [
                reference_mean,
                production_mean
            ]
        })

        fig = px.bar(
            mean_df,
            x="Dataset",
            y="Mean",
            color="Dataset",
            text_auto=".4g"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    if details.get("expected_drift_feature"):

        st.info(
            "This feature was designated for "
            "artificial drift in the experiment."
        )

    with st.expander("Detailed Feature Statistics"):

        st.json(details)

    st.subheader("Feature Drift Report")

    display_table(
        filtered.to_dict("records"),
        [
            "feature",
            "psi",
            "jsd",
            "p_value",
            "severity"
        ]
    )

    download_csv(
        filtered.to_dict("records"),
        "feature_drift_report.csv",
        "drift_csv"
    )


# ============================================================
# 3. MODEL PERFORMANCE PAGE
# ============================================================

def performance_page(run_id):

    page_header(
        "Model Performance",
        "Compare validation and production performance."
    )

    records = api.get_performance(run_id)

    if not records:

        display_empty_state(
            "No labeled performance metrics available."
        )

        return

    df = pd.DataFrame(records)

    df["Dataset"] = df["dataset"].map(
        DATASET_LABELS
    ).fillna(df["dataset"])

    performance_map = {
        row["dataset"]: row
        for row in records
    }

    original = performance_map.get(
        "original_production", {}
    )

    drifted = performance_map.get(
        "drifted_production", {}
    )

    cols = st.columns(4)

    for col, metric, label in zip(
        cols,
        ["accuracy", "recall", "f1_score", "roc_auc"],
        ["Accuracy", "Recall", "F1 Score", "ROC-AUC"]
    ):

        old_value = original.get(metric)

        new_value = drifted.get(metric)

        delta = None

        if old_value is not None and new_value is not None:

            delta = (
                f"{(new_value - old_value) * 100:+.2f} pp"
            )

        col.metric(
            f"Drifted {label}",
            format_percentage(new_value),
            delta
        )

    available_metrics = [

        metric

        for metric in PERFORMANCE_METRICS

        if metric in df.columns
        and df[metric].notna().any()
    ]

    selected_metrics = st.multiselect(

        "Select performance metrics",

        available_metrics,

        default=available_metrics[:5],

        format_func=lambda metric:
            PERFORMANCE_METRICS[metric]
    )

    if selected_metrics:

        long_df = df.melt(
            id_vars=["Dataset"],
            value_vars=selected_metrics,
            var_name="Metric",
            value_name="Value"
        ).dropna(subset=["Value"])

        long_df["Metric"] = long_df[
            "Metric"
        ].map(PERFORMANCE_METRICS)

        fig = px.bar(
            long_df,
            x="Metric",
            y="Value",
            color="Dataset",
            barmode="group",
            text_auto=".3f"
        )

        fig.update_yaxes(
            range=[0, 1],
            tickformat=".0%"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Performance Degradation")

    changes = []

    for metric, label in PERFORMANCE_METRICS.items():

        old = original.get(metric)

        new = drifted.get(metric)

        if old is None or new is None:
            continue

        change = new - old

        degradation = (
            change
            if metric == "error_rate"
            else -change
        )

        severity = (

            "CRITICAL" if degradation >= 0.05

            else "WARNING" if degradation >= 0.02

            else "NORMAL"
        )

        changes.append({

            "Metric": label,

            "Original": old,

            "Drifted": new,

            "Change (pp)": round(
                change * 100, 4
            ),

            "Severity": severity
        })

    if changes:

        change_df = pd.DataFrame(changes)

        fig = px.bar(
            change_df,
            x="Metric",
            y="Change (pp)",
            color="Severity",
            color_discrete_map=SEVERITY_COLORS
        )

        fig.add_hline(y=0)

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            change_df,
            hide_index=True,
            use_container_width=True
        )

    st.subheader("Confusion Matrices")

    matrix_columns = st.columns(2)

    for col, dataset in zip(
        matrix_columns,
        [
            "original_production",
            "drifted_production"
        ]
    ):

        row = performance_map.get(dataset, {})

        details = row.get("details") or {}

        matrix = details.get("confusion_matrix")

        with col:

            st.write(
                DATASET_LABELS[dataset]
            )

            if matrix is not None:

                fig = go.Figure(
                    data=go.Heatmap(
                        z=matrix,
                        x=["Non-default", "Default"],
                        y=["Non-default", "Default"],
                        colorscale="Blues",
                        text=matrix,
                        texttemplate="%{text}"
                    )
                )

                fig.update_layout(
                    xaxis_title="Predicted",
                    yaxis_title="Actual",
                    height=350
                )

                fig.update_yaxes(
                    autorange="reversed"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:

                st.info(
                    "Confusion matrix unavailable."
                )

    st.subheader("Performance Report")

    display_table(
        records,
        ["dataset"] + list(
            PERFORMANCE_METRICS.keys()
        )
    )

    download_csv(
        records,
        "model_performance.csv",
        "performance_csv"
    )


# ============================================================
# 4. PREDICTION DRIFT PAGE
# ============================================================

def prediction_drift_page(run_id, summary):

    page_header(
        "Prediction Drift",
        "Analyze prediction probability and class shifts."
    )

    records = api.get_prediction_drift(run_id)

    if not records:

        display_empty_state(
            "No prediction drift records available."
        )

        return

    df = pd.DataFrame(records)

    selected = st.selectbox(
        "Select comparison",
        df["comparison"].tolist()
    )

    row = df[
        df["comparison"] == selected
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Probability PSI",
        format_number(
            row.get("probability_psi")
        )
    )

    c2.metric(
        "Probability JSD",
        format_number(
            row.get("probability_jsd")
        )
    )

    c3.metric(
        "Prediction PSI",
        format_number(
            row.get("prediction_psi")
        )
    )

    with c4:

        st.caption("Severity")

        status_indicator(
            row.get("severity", "UNKNOWN")
        )

    st.subheader("PSI Comparison")

    fig = px.bar(
        df,
        x="comparison",
        y=[
            "probability_psi",
            "prediction_psi"
        ],
        barmode="group"
    )

    fig.add_hline(
        y=0.25,
        line_dash="dash",
        line_color="#ef4444"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("JSD Comparison")

    fig = px.bar(
        df,
        x="comparison",
        y=[
            "probability_jsd",
            "prediction_jsd"
        ],
        barmode="group"
    )

    fig.add_hline(
        y=0.10,
        line_dash="dash",
        line_color="#ef4444"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    details = row.get("details") or {}

    baseline = details.get(
        "baseline_default_rate"
    )

    current = details.get(
        "current_default_rate"
    )

    if baseline is not None and current is not None:

        st.subheader("Predicted Default Rate")

        rate_df = pd.DataFrame({

            "Dataset": [
                "Baseline",
                "Current"
            ],

            "Rate": [
                baseline,
                current
            ]
        })

        fig = px.bar(
            rate_df,
            x="Dataset",
            y="Rate",
            color="Dataset",
            text_auto=".2%"
        )

        fig.update_yaxes(
            tickformat=".1%"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    run = summary.get(
        "monitoring_run", {}
    )

    monitoring = (
        run.get("summary") or {}
    ).get("monitoring", {})

    paired = monitoring.get(
        "paired_prediction_analysis"
    ) or {}

    if paired:

        st.subheader(
            "Paired Prediction Analysis"
        )

        a, b, c = st.columns(3)

        a.metric(
            "Changed Predictions",
            paired.get("changed_predictions", 0)
        )

        b.metric(
            "Default → Non-default",
            paired.get("default_to_non_default", 0)
        )

        c.metric(
            "Non-default → Default",
            paired.get("non_default_to_default", 0)
        )

        st.metric(
            "Prediction Change Rate",
            format_percentage(
                paired.get("prediction_change_rate")
            )
        )

    display_table(
        records,
        [
            "comparison",
            "probability_psi",
            "probability_jsd",
            "prediction_psi",
            "prediction_jsd",
            "default_rate_change",
            "severity"
        ]
    )

    download_csv(
        records,
        "prediction_drift.csv",
        "prediction_csv"
    )


# ============================================================
# 5. ALERTS PAGE
# ============================================================

def alerts_page(run_id):

    page_header(
        "Monitoring Alerts",
        "Inspect detected anomalies and their severity."
    )

    records = api.get_alerts(run_id)

    if not records:

        st.success(
            "No alerts recorded for this run."
        )

        return

    df = pd.DataFrame(records)

    a, b, c = st.columns(3)

    a.metric(
        "Total Alerts",
        len(df)
    )

    b.metric(
        "Critical Alerts",
        int((df["severity"] == "CRITICAL").sum())
    )

    c.metric(
        "Warning Alerts",
        int((df["severity"] == "WARNING").sum())
    )

    left, right = st.columns(2)

    with left:

        severity = df[
            "severity"
        ].value_counts().reset_index()

        severity.columns = [
            "Severity", "Count"
        ]

        fig = px.pie(
            severity,
            names="Severity",
            values="Count",
            color="Severity",
            color_discrete_map=SEVERITY_COLORS,
            hole=0.5
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        categories = df[
            "category"
        ].value_counts().reset_index()

        categories.columns = [
            "Category", "Count"
        ]

        fig = px.bar(
            categories,
            x="Count",
            y="Category",
            orientation="h"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    severity_filter = st.multiselect(
        "Severity",
        sorted(df["severity"].unique()),
        default=sorted(df["severity"].unique())
    )

    categories = sorted(
        df["category"].dropna().unique()
    )

    category_filter = st.multiselect(
        "Alert Categories",
        categories,
        default=categories
    )

    filtered = df[
        df["severity"].isin(severity_filter)
        & df["category"].isin(category_filter)
    ]

    display_table(
        filtered.to_dict("records"),
        [
            "severity",
            "category",
            "title",
            "feature",
            "metric",
            "observed_value",
            "status"
        ]
    )

    st.subheader("Alert Details")

    for _, alert in filtered.iterrows():

        title = (
            f"{alert['severity']} — "
            f"{alert['title']}"
        )

        with st.expander(title):

            status_indicator(
                alert["severity"]
            )

            st.write(
                alert.get("description", "")
            )

            st.write(
                "**Metric:**",
                alert.get("metric")
            )

            st.write(
                "**Observed value:**",
                alert.get("observed_value")
            )

            st.write(
                "**Recommendation:**",
                alert.get("recommendation")
            )

            st.json(
                alert.get("evidence") or {}
            )

    download_csv(
        filtered.to_dict("records"),
        "monitoring_alerts.csv",
        "alerts_csv"
    )


# ============================================================
# 6. INCIDENT MANAGEMENT PAGE
# ============================================================

def incidents_page(run_id):

    page_header(
        "Incident Management",
        "Inspect current and historical monitoring incidents."
    )

    show_all = st.toggle(
        "Show incidents from all monitoring runs",
        value=False
    )

    records = api.get_incidents(
        None if show_all else run_id
    )

    if not records:

        st.info("No incidents available.")

        return

    df = pd.DataFrame(records)

    severity_options = sorted(
        df["severity"].dropna().unique()
    )

    selected_severity = st.multiselect(
        "Incident severity",
        severity_options,
        default=severity_options
    )

    status_options = sorted(
        df["status"].dropna().unique()
    )

    selected_status = st.multiselect(
        "Incident status",
        status_options,
        default=status_options
    )

    filtered = df[
        df["severity"].isin(selected_severity)
        & df["status"].isin(selected_status)
    ]

    display_table(
        filtered.to_dict("records"),
        [
            "incident_id",
            "title",
            "severity",
            "status",
            "condition",
            "alert_count",
            "detected_at"
        ]
    )

    if filtered.empty:
        return

    incident_map = {
        row["incident_id"]: row
        for row in filtered.to_dict("records")
    }

    selected_id = st.selectbox(
        "Select incident",
        list(incident_map),
        format_func=lambda incident_id:
            incident_map[incident_id]["title"]
            + " | "
            + incident_id[:8]
    )

    details = api.get_incident_details(
        selected_id
    )

    incident = details["incident"]

    st.subheader(
        incident.get("title", "Incident")
    )

    status_indicator(
        incident.get("severity")
    )

    st.write(
        "**Status:**",
        incident.get("status")
    )

    st.write(
        "**Condition:**",
        incident.get("condition")
    )

    st.write(
        incident.get("description")
    )

    incident_details = incident.get(
        "details"
    ) or {}

    st.write(
        "**Affected features:**",
        ", ".join(
            incident_details.get(
                "affected_features", []
            )
        ) or "N/A"
    )

    st.write(
        "**Recorded root cause:**",
        incident.get("root_cause")
        or "Not confirmed"
    )

    st.write(
        "**Recorded resolution:**",
        incident.get("resolution")
        or "Not resolved"
    )

    st.metric(
        "Associated AI Reports",
        details.get("total_ai_reports", 0)
    )

    with st.expander("Complete Incident Evidence"):

        st.json(incident_details)

    download_json(
        details,
        f"incident_{selected_id}.json",
        "incident_json"
    )


# ============================================================
# 7. GENAI INSIGHTS PAGE
# ============================================================

def genai_page(run_id):

    page_header(
        "Generative AI Insights",
        "Evidence-grounded incident analysis and remediation."
    )

    reports = api.get_ai_reports(
        run_id=run_id
    )

    if not reports:

        st.info(
            "No AI reports are available for this run. "
            "Generate an analysis using the GenAI engine."
        )

        return

    report_map = {
        report["report_id"]: report
        for report in reports
    }

    report_id = st.selectbox(
        "Select AI Report",
        list(report_map),
        format_func=lambda value:
            str(report_map[value].get("created_at"))
            + " | "
            + value[:8]
    )

    database_report = report_map[report_id]

    report = database_report.get(
        "full_report"
    ) or {}

    analysis = report.get(
        "analysis", {}
    )

    if not analysis:

        st.warning(
            "The selected report has no analysis content."
        )

        return

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.caption("Incident Severity")

        status_indicator(
            report.get("severity", "UNKNOWN")
        )

    with c2:

        st.caption("AI Risk Level")

        status_indicator(
            report.get("risk_level", "UNKNOWN")
        )

    c3.metric(
        "Root Cause Hypotheses",
        len(
            analysis.get("root_cause_analysis", [])
        )
    )

    c4.metric(
        "Recommendations",
        len(
            analysis.get("recommendations", [])
        )
    )

    st.caption(
        f"Provider: {report.get('llm_provider', 'N/A')} | "
        f"Model: {report.get('llm_model', 'N/A')}"
    )

    st.warning(
        "AI-generated findings are hypotheses. "
        "Human verification is required before action."
    )

    st.subheader("Incident Summary")

    st.write(
        analysis.get("incident_summary", "")
    )

    st.subheader("Root Cause Hypotheses")

    for index, cause in enumerate(
        analysis.get("root_cause_analysis", []),
        start=1
    ):

        with st.container(border=True):

            st.markdown(
                f"**Hypothesis {index}**"
            )

            st.write(
                cause.get("hypothesis", "")
            )

            st.write(
                "**AI-assigned confidence:**",
                cause.get("confidence")
            )

            st.write("**Supporting Evidence**")

            for evidence in cause.get(
                "supporting_evidence", []
            ):

                st.write("•", evidence)

            st.write(
                "**Verification Required**"
            )

            st.write(
                cause.get("verification_required")
            )

    st.subheader("Risk Assessment")

    risk = analysis.get(
        "risk_assessment", {}
    )

    for field, value in risk.items():

        st.markdown(
            f"**{field.replace('_', ' ').title()}**"
        )

        st.write(value)

    st.subheader("Remediation Recommendations")

    for index, recommendation in enumerate(
        analysis.get("recommendations", []),
        start=1
    ):

        with st.container(border=True):

            priority = recommendation.get(
                "priority", "MEDIUM"
            )

            status_indicator(priority)

            st.markdown(
                f"**Recommendation {index}**"
            )

            st.write(
                recommendation.get("action")
            )

            st.write(
                "**Reason:**",
                recommendation.get("reason")
            )

            st.write(
                "**Expected Outcome:**",
                recommendation.get("expected_outcome")
            )

            st.caption(
                "Human approval required."
            )

    st.subheader("Retraining Assessment")

    retraining = analysis.get(
        "retraining_assessment", {}
    )

    st.info(
        retraining.get(
            "recommendation", "N/A"
        )
    )

    st.write(
        retraining.get("reason", "")
    )

    for requirement in retraining.get(
        "validation_required", []
    ):

        st.write("•", requirement)

    st.subheader("Historical RAG Analysis")

    history = analysis.get(
        "historical_analysis", {}
    )

    if history.get("history_available"):

        st.write(
            "**Relevant Sources:**",
            ", ".join(
                history.get("relevant_sources", [])
            )
        )

        for field in [
            "similarities",
            "differences",
            "applicable_lessons"
        ]:

            st.markdown(
                f"**{field.replace('_', ' ').title()}**"
            )

            for value in history.get(field, []):

                st.write("•", value)

        display_table(
            report.get("retrieved_incidents", []),
            [
                "source_id",
                "incident_id",
                "similarity",
                "recorded_resolution_available"
            ]
        )

    else:

        st.info(
            "No sufficiently similar historical incidents "
            "were available. Analysis is based on "
            "current monitoring evidence."
        )

    st.subheader("Analysis Limitations")

    for limitation in analysis.get(
        "limitations", []
    ):

        st.write("•", limitation)

    st.subheader("Overall Explanation")

    st.write(
        analysis.get("overall_explanation", "")
    )

    st.subheader("LLM Usage Statistics")

    tokens = report.get(
        "token_usage", {}
    )

    a, b, c = st.columns(3)

    a.metric(
        "Input Tokens",
        tokens.get("input_tokens") or "N/A"
    )

    b.metric(
        "Output Tokens",
        tokens.get("output_tokens") or "N/A"
    )

    c.metric(
        "Total Tokens",
        tokens.get("total_tokens") or "N/A"
    )

    with st.expander("Response Validation"):

        st.json(
            report.get("validation", {})
        )

    download_json(
        report,
        f"ai_report_{report_id}.json",
        "ai_report_json"
    )


# ============================================================
# 8. MONITORING HISTORY PAGE
# ============================================================

def history_page(runs):

    page_header(
        "Monitoring History",
        "Track monitoring executions and historical alerts."
    )

    if not runs:

        st.info(
            "No monitoring history available."
        )

        return

    df = pd.DataFrame(runs)

    df["monitored_at"] = pd.to_datetime(
        df["monitored_at"],
        errors="coerce",
        utc=True
    )

    df = df.sort_values(
        "monitored_at"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Total Runs",
        len(df)
    )

    b.metric(
        "Critical Runs",
        int(
            (df["overall_status"] == "CRITICAL").sum()
        )
    )

    c.metric(
        "Normal Runs",
        int(
            (df["overall_status"] == "NORMAL").sum()
        )
    )

    st.subheader("Monitoring Alert Trends")

    fig = px.line(
        df,
        x="monitored_at",
        y=[
            "total_alerts",
            "critical_alerts",
            "warning_alerts"
        ],
        markers=True
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Historical Severity")

    severity = df[
        "overall_status"
    ].value_counts().reset_index()

    severity.columns = [
        "Severity",
        "Runs"
    ]

    fig = px.bar(
        severity,
        x="Severity",
        y="Runs",
        color="Severity",
        color_discrete_map=SEVERITY_COLORS
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Monitoring Run Records")

    display_table(
        df.to_dict("records"),
        [
            "run_id",
            "model_name",
            "overall_status",
            "condition",
            "total_alerts",
            "critical_alerts",
            "warning_alerts",
            "monitored_at"
        ]
    )

    download_csv(
        runs,
        "monitoring_history.csv",
        "history_csv"
    )

    if len(runs) == 1:

        st.info(
            "Only one monitoring run is available. "
            "Historical trends will become more useful "
            "after additional monitoring executions."
        )
