
import json
import time
import uuid
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow



# 1. PATH CONFIGURATION


BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "reports"

PLOT_DIR = REPORT_DIR / "anomaly_plots"

DRIFT_REPORT_FILE = (
    REPORT_DIR / "production_drift_report.json"
)

DRIFT_SUMMARY_FILE = (
    REPORT_DIR / "drift_summary.json"
)

MODEL_MONITORING_FILE = (
    REPORT_DIR / "model_monitoring_summary.json"
)

MLFLOW_DB = BASE_DIR / "mlflow.db"

EXPERIMENT_NAME = "Credit Risk Model Monitoring"

ENABLE_MLFLOW = True



# 2. ANOMALY CONFIGURATION


SEVERITY_LEVELS = {
    "NORMAL": 0,
    "WARNING": 1,
    "CRITICAL": 2
}

THRESHOLDS = {

    "psi": {
        "warning": 0.10,
        "critical": 0.25
    },

    "jsd": {
        "warning": 0.05,
        "critical": 0.10
    },

    "performance_drop": {
        "warning": 0.02,
        "critical": 0.05
    },

    "default_rate_change": {
        "warning": 0.05,
        "critical": 0.10
    },

    "missing_rate_increase": {
        "warning": 0.02,
        "critical": 0.05
    },

    "prediction_change_rate": {
        "warning": 0.05,
        "critical": 0.10
    },

    "drifted_feature_ratio": {
        "warning": 0.20,
        "critical": 0.40
    }
}

PERFORMANCE_METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "auc",
    "average_precision",
    "error_rate"
]



# 3. UTILITY FUNCTIONS


def current_timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat()


def load_json(file_path):

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required report not found: {file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    print(f"Loaded: {file_path.name}")

    return data


def save_json(data, filename):

    output_file = REPORT_DIR / filename

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )

    print(f"Saved: {output_file}")


def classify_severity(value, threshold_name):

    thresholds = THRESHOLDS[threshold_name]

    if value >= thresholds["critical"]:

        return "CRITICAL"

    if value >= thresholds["warning"]:

        return "WARNING"

    return "NORMAL"


def maximum_severity(statuses):

    return max(
        ["NORMAL"] + list(statuses),
        key=lambda status: SEVERITY_LEVELS[status]
    )



# 4. GENERATE ALERT OBJECT


def create_alert(
    category,
    severity,
    title,
    description,
    metric,
    observed_value,
    threshold_name,
    recommendation,
    feature=None,
    evidence=None
):

    fingerprint = hashlib.sha256(

        f"{category}|{feature}|{metric}".encode(
            "utf-8"
        )

    ).hexdigest()[:16]

    return {

        "alert_id": str(uuid.uuid4()),

        "fingerprint": fingerprint,

        "timestamp": current_timestamp(),

        "category": category,

        "severity": severity,

        "title": title,

        "description": description,

        "feature": feature,

        "metric": metric,

        "observed_value": float(observed_value),

        "thresholds": THRESHOLDS.get(
            threshold_name
        ),

        "evidence": evidence or {},

        "recommendation": recommendation,

        "status": "OPEN",

        "source": "rule_based_engine"
    }



# 5. FEATURE DRIFT ANOMALIES


def detect_feature_anomalies(drift_results):

    alerts = []

    for result in drift_results:

        feature = result["feature"]

        psi = float(result["psi"])

        jsd = float(result["jsd"])

        psi_status = classify_severity(
            psi,
            "psi"
        )

        jsd_status = classify_severity(
            jsd,
            "jsd"
        )

        severity = maximum_severity([
            psi_status,
            jsd_status
        ])

        if severity == "NORMAL":
            continue

        # Create one alert per feature to avoid
        # duplicate alerts from PSI and JSD.

        primary_metric = (
            "psi"
            if SEVERITY_LEVELS[psi_status]
            >= SEVERITY_LEVELS[jsd_status]
            else "jsd"
        )

        observed_value = (
            psi if primary_metric == "psi"
            else jsd
        )

        alert = create_alert(

            category="DATA_DRIFT",

            severity=severity,

            title=f"Distribution drift in {feature}",

            description=(
                f"Feature {feature} has distribution "
                f"drift. PSI={psi:.4f}, JSD={jsd:.4f}."
            ),

            metric=primary_metric,

            observed_value=observed_value,

            threshold_name=primary_metric,

            feature=feature,

            recommendation=(
                "Investigate the feature distribution, "
                "data collection process and preprocessing. "
                "Evaluate its relationship with model "
                "performance before considering retraining."
            ),

            evidence={

                "psi": psi,

                "jsd": jsd,

                "reference_mean": result.get(
                    "reference_mean"
                ),

                "production_mean": result.get(
                    "production_mean"
                ),

                "mean_change_percentage": result.get(
                    "mean_change_percentage"
                ),

                "adjusted_p_value": result.get(
                    "adjusted_p_value"
                ),

                "expected_drift_feature": result.get(
                    "expected_drift_feature",
                    False
                )
            }
        )

        alerts.append(alert)

    return alerts



# 6. SYSTEM-WIDE DATA DRIFT


def detect_global_drift(drift_summary):

    production = drift_summary[
        "comparisons"
    ]["production"]

    total_features = production[
        "total_features"
    ]

    drifted_features = production[
        "drifted_features"
    ]

    if total_features <= 0:

        raise ValueError(
            "Invalid monitored feature count."
        )

    drift_ratio = (
        drifted_features / total_features
    )

    severity = classify_severity(
        drift_ratio,
        "drifted_feature_ratio"
    )

    if severity == "NORMAL":
        return []

    return [

        create_alert(

            category="SYSTEM_DATA_DRIFT",

            severity=severity,

            title="Widespread feature distribution drift",

            description=(
                f"{drifted_features} out of "
                f"{total_features} monitored features "
                f"have drifted ({drift_ratio:.2%})."
            ),

            metric="drifted_feature_ratio",

            observed_value=drift_ratio,

            threshold_name="drifted_feature_ratio",

            recommendation=(
                "Investigate common upstream data changes. "
                "Check whether multiple engineered features "
                "are affected by the same raw feature."
            ),

            evidence={

                "total_features": total_features,

                "drifted_features": drifted_features,

                "detected_features": production.get(
                    "detected_features",
                    []
                )
            }
        )
    ]


# 7. MODEL PERFORMANCE ANOMALIES


def detect_performance_anomalies(monitoring):

    alerts = []

    comparisons = monitoring[
        "performance_degradation"
    ]

    for result in comparisons:

        # Focus on the controlled comparison
        # using the same production records.

        if result["comparison"] != (
            "original_vs_drifted"
        ):
            continue

        metric = result["metric"]

        if metric not in PERFORMANCE_METRICS:
            continue

        degradation = float(
            result["degradation"]
        )

        severity = classify_severity(
            degradation,
            "performance_drop"
        )

        if severity == "NORMAL":
            continue

        alert = create_alert(

            category="MODEL_PERFORMANCE",

            severity=severity,

            title=f"Model {metric} degradation",

            description=(
                f"{metric} changed from "
                f"{result['baseline_value']:.4f} to "
                f"{result['current_value']:.4f}. "
                f"Degradation={degradation:.4f}."
            ),

            metric=metric,

            observed_value=degradation,

            threshold_name="performance_drop",

            recommendation=(
                "Review validation results, prediction "
                "errors, feature drift and label quality. "
                "Evaluate corrective actions using "
                "independent labeled data."
            ),

            evidence={

                "comparison": result["comparison"],

                "baseline_value":
                    result["baseline_value"],

                "current_value":
                    result["current_value"],

                "absolute_change":
                    result["absolute_change"],

                "relative_change_percentage":
                    result.get(
                        "relative_change_percentage"
                    )
            }
        )

        alerts.append(alert)

    return alerts



# 8. PREDICTION DISTRIBUTION ANOMALIES


def detect_prediction_anomalies(monitoring):

    alerts = []

    for result in monitoring["prediction_drift"]:

        if result["comparison"] != (
            "reference_vs_drifted"
        ):
            continue

        for prefix in [
            "probability",
            "prediction"
        ]:

            psi = float(
                result[f"{prefix}_psi"]
            )

            jsd = float(
                result[f"{prefix}_jsd"]
            )

            psi_status = classify_severity(
                psi,
                "psi"
            )

            jsd_status = classify_severity(
                jsd,
                "jsd"
            )

            severity = maximum_severity([
                psi_status,
                jsd_status
            ])

            if severity == "NORMAL":
                continue

            primary_metric = (
                "psi"
                if SEVERITY_LEVELS[psi_status]
                >= SEVERITY_LEVELS[jsd_status]
                else "jsd"
            )

            observed_value = (
                psi if primary_metric == "psi"
                else jsd
            )

            alert = create_alert(

                category="PREDICTION_DRIFT",

                severity=severity,

                title=f"{prefix.title()} distribution drift",

                description=(
                    f"Model {prefix} distribution changed. "
                    f"PSI={psi:.4f}, JSD={jsd:.4f}."
                ),

                metric=f"{prefix}_{primary_metric}",

                observed_value=observed_value,

                threshold_name=primary_metric,

                recommendation=(
                    "Compare model output distributions "
                    "and investigate the relationship "
                    "between input drift and predictions."
                ),

                evidence={

                    "comparison": result["comparison"],

                    "psi": psi,

                    "jsd": jsd,

                    "mean_probability_change":
                        result.get(
                            "mean_probability_change"
                        )
                }
            )

            alerts.append(alert)

    return alerts



# 9. PREDICTED DEFAULT RATE ANOMALY


def detect_default_rate_anomaly(monitoring):

    alerts = []

    for result in monitoring["prediction_drift"]:

        if result["comparison"] != (
            "original_vs_drifted"
        ):
            continue

        rate_change = abs(
            result["default_rate_change"]
        )

        severity = classify_severity(
            rate_change,
            "default_rate_change"
        )

        if severity == "NORMAL":
            continue

        alerts.append(

            create_alert(

                category="DEFAULT_RATE_CHANGE",

                severity=severity,

                title="Predicted default rate changed",

                description=(
                    f"Predicted default rate changed "
                    f"from {result['baseline_default_rate']:.2%} "
                    f"to {result['current_default_rate']:.2%}."
                ),

                metric="default_rate_change",

                observed_value=rate_change,

                threshold_name="default_rate_change",

                recommendation=(
                    "Investigate prediction distribution "
                    "changes, feature shifts and model "
                    "calibration. Compare against actual "
                    "default labels when available."
                ),

                evidence={

                    "baseline_default_rate":
                        result["baseline_default_rate"],

                    "current_default_rate":
                        result["current_default_rate"],

                    "signed_rate_change":
                        result["default_rate_change"]
                }
            )
        )

    return alerts



# 10. DATA QUALITY ANOMALIES


def detect_data_quality_anomalies(drift_results):

    alerts = []

    for result in drift_results:

        feature = result["feature"]

        # Drift report stores missing percentages
        # on a 0 to 100 scale.

        reference_missing = (
            result["reference_missing_percentage"]
            / 100
        )

        production_missing = (
            result["production_missing_percentage"]
            / 100
        )

        increase = (
            production_missing - reference_missing
        )

        severity = classify_severity(
            increase,
            "missing_rate_increase"
        )

        if severity == "NORMAL":
            continue

        alerts.append(

            create_alert(

                category="DATA_QUALITY",

                severity=severity,

                title=f"Missing values increased in {feature}",

                description=(
                    f"Missing rate increased from "
                    f"{reference_missing:.2%} to "
                    f"{production_missing:.2%}."
                ),

                metric="missing_rate_increase",

                observed_value=increase,

                threshold_name="missing_rate_increase",

                feature=feature,

                recommendation=(
                    "Check upstream data ingestion, "
                    "schema consistency, missing value "
                    "handling and feature generation."
                ),

                evidence={

                    "reference_missing_rate":
                        reference_missing,

                    "production_missing_rate":
                        production_missing
                }
            )
        )

    return alerts



# 11. INDIVIDUAL PREDICTION CHANGE ANOMALY


def detect_paired_prediction_anomaly(monitoring):

    paired = monitoring.get(
        "paired_prediction_analysis"
    )

    if not paired:
        return []

    change_rate = float(
        paired["prediction_change_rate"]
    )

    severity = classify_severity(
        change_rate,
        "prediction_change_rate"
    )

    if severity == "NORMAL":
        return []

    return [

        create_alert(

            category="PREDICTION_INSTABILITY",

            severity=severity,

            title="Individual predictions changed",

            description=(
                f"{paired['changed_predictions']} out of "
                f"{paired['total_records']} predictions "
                f"changed after artificial drift "
                f"({change_rate:.2%})."
            ),

            metric="prediction_change_rate",

            observed_value=change_rate,

            threshold_name="prediction_change_rate",

            recommendation=(
                "Review records whose predictions changed "
                "and investigate model sensitivity to "
                "the modified features."
            ),

            evidence=paired
        )
    ]



# 12. PERFORMANCE LABEL AVAILABILITY


def detect_missing_labels(monitoring):

    availability = monitoring.get(
        "performance_labels_available",
        {}
    )

    alerts = []

    for dataset in [
        "original_production",
        "drifted_production"
    ]:

        if availability.get(dataset) is True:
            continue

        alerts.append(

            create_alert(

                category="MONITORING_COVERAGE",

                severity="WARNING",

                title=f"Actual labels unavailable: {dataset}",

                description=(
                    "Model performance cannot be "
                    "fully evaluated without actual labels."
                ),

                metric="labels_available",

                observed_value=0,

                threshold_name=None,

                recommendation=(
                    "Collect actual outcomes and evaluate "
                    "performance when labels become available."
                ),

                evidence={
                    "dataset": dataset
                }
            )
        )

    return alerts



# 13. COMBINED RULE-BASED ANOMALY ANALYSIS


def analyze_combined_conditions(
    drift_results,
    monitoring
):

    data_drift = any(

        classify_severity(
            result["psi"],
            "psi"
        ) != "NORMAL"

        or classify_severity(
            result["jsd"],
            "jsd"
        ) != "NORMAL"

        for result in drift_results
    )

    performance_alerts = (
        detect_performance_anomalies(
            monitoring
        )
    )

    performance_degradation = bool(
        performance_alerts
    )

    labels_available = all(

        monitoring.get(
            "performance_labels_available",
            {}
        ).get(dataset) is True

        for dataset in [
            "original_production",
            "drifted_production"
        ]
    )

    if not labels_available:

        condition = "INSUFFICIENT_LABELS"

        explanation = (
            "Model performance cannot be fully assessed."
        )

    elif data_drift and performance_degradation:

        condition = "DRIFT_WITH_DEGRADATION"

        explanation = (
            "Data drift and model performance degradation "
            "were both detected. Their relationship "
            "requires investigation."
        )

    elif data_drift:

        condition = "DRIFT_WITHOUT_DEGRADATION"

        explanation = (
            "Data drift was detected, but monitored "
            "performance drops did not exceed thresholds."
        )

    elif performance_degradation:

        condition = "DEGRADATION_WITHOUT_DRIFT"

        explanation = (
            "Performance degradation was detected without "
            "threshold-level feature drift. Possible causes "
            "include concept drift, label issues or "
            "unmonitored distribution changes."
        )

    else:

        condition = "STABLE"

        explanation = (
            "No threshold-level feature drift or "
            "performance degradation was detected."
        )

    return {

        "condition": condition,

        "data_drift_detected": data_drift,

        "performance_degradation_detected":
            performance_degradation,

        "labels_available": labels_available,

        "explanation": explanation
    }



# 14. GENERATE INCIDENT


def generate_incident(
    alerts,
    monitoring,
    combined_analysis,
    drift_summary
):

    if not alerts:
        return None

    overall_severity = maximum_severity([

        alert["severity"]

        for alert in alerts
    ])

    affected_features = sorted({

        alert["feature"]

        for alert in alerts

        if alert["feature"] is not None
    })

    categories = sorted({

        alert["category"]

        for alert in alerts
    })

    incident = {

        "incident_id": str(uuid.uuid4()),

        "timestamp": current_timestamp(),

        "title": (
            f"{overall_severity} monitoring incident"
        ),

        "severity": overall_severity,

        "status": "OPEN",

        "model": monitoring["selected_model"],

        "prediction_threshold":
            monitoring["threshold"],

        "condition":
            combined_analysis["condition"],

        "description":
            combined_analysis["explanation"],

        "alert_count": len(alerts),

        "critical_alerts": sum(

            alert["severity"] == "CRITICAL"

            for alert in alerts
        ),

        "warning_alerts": sum(

            alert["severity"] == "WARNING"

            for alert in alerts
        ),

        "affected_features": affected_features,

        "anomaly_categories": categories,

        "alert_ids": [

            alert["alert_id"]

            for alert in alerts
        ],

        "monitoring_context": {

            "drift_summary":
                drift_summary["comparisons"]["production"],

            "performance_metrics":
                monitoring["performance_metrics"],

            "prediction_drift":
                monitoring["prediction_drift"],

            "paired_prediction_analysis":
                monitoring.get(
                    "paired_prediction_analysis"
                )
        },

        "root_cause": None,

        "ai_analysis": None,

        "resolution": None,

        "resolved_at": None
    }

    return incident


# 15. GENERATE RECOMMENDATIONS


def generate_recommendations(alerts):

    recommendations = []

    seen = set()

    ordered_alerts = sorted(

        alerts,

        key=lambda alert: SEVERITY_LEVELS[
            alert["severity"]
        ],

        reverse=True
    )

    for alert in ordered_alerts:

        recommendation = alert[
            "recommendation"
        ]

        if recommendation in seen:
            continue

        seen.add(recommendation)

        recommendations.append({

            "priority": alert["severity"],

            "category": alert["category"],

            "recommendation": recommendation
        })

    return recommendations



# 16. GENERATE ANOMALY SUMMARY

def generate_summary(
    alerts,
    incident,
    combined_analysis,
    monitoring,
    drift_summary
):

    severity_counts = Counter(

        alert["severity"]

        for alert in alerts
    )

    category_counts = Counter(

        alert["category"]

        for alert in alerts
    )

    overall_status = maximum_severity([

        alert["severity"]

        for alert in alerts
    ])

    return {

        "timestamp": current_timestamp(),

        "selected_model":
            monitoring["selected_model"],

        "overall_status": overall_status,

        "total_alerts": len(alerts),

        "critical_alerts":
            severity_counts.get("CRITICAL", 0),

        "warning_alerts":
            severity_counts.get("WARNING", 0),

        "alert_categories":
            dict(category_counts),

        "affected_features": sorted({

            alert["feature"]

            for alert in alerts

            if alert["feature"] is not None
        }),

        "data_drift_status":
            drift_summary[
                "comparisons"
            ]["production"]["overall_status"],

        "model_monitoring_status":
            monitoring["overall_status"],

        "combined_analysis":
            combined_analysis,

        "incident_generated":
            incident is not None,

        "incident_id":
            incident["incident_id"]
            if incident else None,

        "recommendations":
            generate_recommendations(alerts),

        "thresholds": THRESHOLDS
    }



# 17. SAVE ALERT REPORTS


def save_reports(alerts, incident, summary):

    save_json(
        alerts,
        "alerts.json"
    )

    save_json(
        summary,
        "anomaly_summary.json"
    )

    save_json(
        [incident] if incident else [],
        "incidents.json"
    )

    save_json(
        summary["recommendations"],
        "recommendations.json"
    )

    columns = [

        "alert_id",

        "fingerprint",

        "timestamp",

        "category",

        "severity",

        "title",

        "description",

        "feature",

        "metric",

        "observed_value",

        "recommendation",

        "status"
    ]

    alerts_df = pd.DataFrame(
        alerts
    ).reindex(columns=columns)

    alerts_df.to_csv(

        REPORT_DIR / "alerts.csv",

        index=False
    )

    incident_columns = [

        "incident_id",

        "timestamp",

        "title",

        "severity",

        "status",

        "model",

        "condition",

        "alert_count",

        "critical_alerts",

        "warning_alerts"
    ]

    incidents_df = pd.DataFrame(

        [incident] if incident else []

    ).reindex(columns=incident_columns)

    incidents_df.to_csv(

        REPORT_DIR / "incidents.csv",

        index=False
    )

    print("Alert and incident reports saved.")



# 18. ALERT SEVERITY VISUALIZATION


def plot_alert_severity(summary):

    labels = [
        "Warning",
        "Critical"
    ]

    values = [

        summary["warning_alerts"],

        summary["critical_alerts"]
    ]

    plt.figure(figsize=(8, 5))

    bars = plt.bar(

        labels,

        values,

        color=[
            "orange",
            "crimson"
        ]
    )

    for bar, value in zip(
        bars,
        values
    ):

        plt.text(

            bar.get_x() + bar.get_width() / 2,

            value + 0.1,

            str(value),

            ha="center"
        )

    plt.title("Monitoring Alerts by Severity")

    plt.ylabel("Number of Alerts")

    plt.ylim(
        0,
        max(values + [1]) * 1.2 + 1
    )

    plt.tight_layout()

    plt.savefig(

        PLOT_DIR / "alert_severity.png",

        dpi=150
    )

    plt.close()



# 19. ALERT CATEGORY VISUALIZATION


def plot_alert_categories(summary):

    categories = summary[
        "alert_categories"
    ]

    plt.figure(figsize=(11, 6))

    if categories:

        plt.barh(

            list(categories.keys()),

            list(categories.values()),

            color="steelblue"
        )

        plt.xlabel("Number of Alerts")

    else:

        plt.text(

            0.5,

            0.5,

            "No active alerts",

            ha="center",

            va="center",

            transform=plt.gca().transAxes
        )

    plt.title("Anomaly Categories")

    plt.tight_layout()

    plt.savefig(

        PLOT_DIR / "alert_categories.png",

        dpi=150
    )

    plt.close()



# 20. FEATURE ANOMALY VISUALIZATION


def plot_feature_anomalies(drift_results):

    df = pd.DataFrame(
        drift_results
    )

    df["severity"] = df.apply(

        lambda row: maximum_severity([

            classify_severity(
                row["psi"],
                "psi"
            ),

            classify_severity(
                row["jsd"],
                "jsd"
            )
        ]),

        axis=1
    )

    df = df[
        df["severity"] != "NORMAL"
    ].sort_values("psi")

    plt.figure(figsize=(11, 7))

    if not df.empty:

        colors = df["severity"].map({

            "WARNING": "orange",

            "CRITICAL": "crimson"
        })

        plt.barh(

            df["feature"],

            df["psi"],

            color=colors
        )

        plt.axvline(

            THRESHOLDS["psi"]["warning"],

            color="orange",

            linestyle="--",

            label="PSI warning"
        )

        plt.axvline(

            THRESHOLDS["psi"]["critical"],

            color="red",

            linestyle="--",

            label="PSI critical"
        )

        plt.legend()

    else:

        plt.text(

            0.5,

            0.5,

            "No feature drift anomalies",

            ha="center",

            va="center",

            transform=plt.gca().transAxes
        )

    plt.xlabel("Population Stability Index")

    plt.title("Features with Drift Anomalies")

    plt.tight_layout()

    plt.savefig(

        PLOT_DIR / "feature_anomalies.png",

        dpi=150
    )

    plt.close()


# 21. MLFLOW INTEGRATION


def log_to_mlflow(summary):

    if not ENABLE_MLFLOW:
        return

    mlflow.set_tracking_uri(

        f"sqlite:///{MLFLOW_DB.as_posix()}"
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    with mlflow.start_run(

        run_name="Anomaly and Severity Detection"
    ):

        mlflow.set_tag(

            "run_type",

            "anomaly_detection"
        )

        mlflow.set_tag(

            "overall_status",

            summary["overall_status"]
        )

        mlflow.set_tag(

            "condition",

            summary[
                "combined_analysis"
            ]["condition"]
        )

        mlflow.log_param(

            "selected_model",

            summary["selected_model"]
        )

        mlflow.log_metrics({

            "total_alerts":
                summary["total_alerts"],

            "critical_alerts":
                summary["critical_alerts"],

            "warning_alerts":
                summary["warning_alerts"],

            "affected_feature_count":
                len(summary["affected_features"]),

            "severity_level":
                SEVERITY_LEVELS[
                    summary["overall_status"]
                ]
        })

        for filename in [

            "alerts.json",

            "anomaly_summary.json",

            "incidents.json",

            "recommendations.json"
        ]:

            mlflow.log_artifact(

                str(REPORT_DIR / filename),

                artifact_path="anomaly_reports"
            )

        mlflow.log_artifacts(

            str(PLOT_DIR),

            artifact_path="anomaly_plots"
        )

    print("MLflow anomaly tracking completed.")


# 22. DISPLAY ALERTS


def print_alerts(alerts):

    print("\n" + "=" * 85)

    print("DETECTED ANOMALIES")

    print("=" * 85)

    if not alerts:

        print("No active anomalies detected.")

        return

    for index, alert in enumerate(
        alerts,
        start=1
    ):

        print(

            f"\n[{index}] "

            f"[{alert['severity']}] "

            f"{alert['title']}"
        )

        print(
            f"Category: {alert['category']}"
        )

        print(
            f"Description: {alert['description']}"
        )

        print(
            f"Recommendation: "
            f"{alert['recommendation']}"
        )


# 23. MAIN FUNCTION


def main():

    start_time = time.perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)

    print("ANOMALY AND SEVERITY DETECTION ENGINE")

    print("=" * 65)

    
    # LOAD PREVIOUS REPORTS
    

    print("\n[1] Loading monitoring reports...")

    drift_results = load_json(
        DRIFT_REPORT_FILE
    )

    drift_summary = load_json(
        DRIFT_SUMMARY_FILE
    )

    monitoring = load_json(
        MODEL_MONITORING_FILE
    )

    alerts = []

   
    # FEATURE DRIFT
   

    print("\n[2] Detecting feature drift anomalies...")

    alerts.extend(
        detect_feature_anomalies(
            drift_results
        )
    )

    alerts.extend(
        detect_global_drift(
            drift_summary
        )
    )

  
    # MODEL PERFORMANCE


    print("\n[3] Detecting performance anomalies...")

    alerts.extend(
        detect_performance_anomalies(
            monitoring
        )
    )

    # PREDICTION DRIFT
    

    print("\n[4] Detecting prediction anomalies...")

    alerts.extend(
        detect_prediction_anomalies(
            monitoring
        )
    )

    alerts.extend(
        detect_default_rate_anomaly(
            monitoring
        )
    )

    alerts.extend(
        detect_paired_prediction_anomaly(
            monitoring
        )
    )

    # DATA QUALITY
    

    print("\n[5] Checking data quality and coverage...")

    alerts.extend(
        detect_data_quality_anomalies(
            drift_results
        )
    )

    alerts.extend(
        detect_missing_labels(
            monitoring
        )
    )

    
    # COMBINED ANALYSIS
   

    print("\n[6] Analyzing combined conditions...")

    combined_analysis = (
        analyze_combined_conditions(

            drift_results,

            monitoring
        )
    )

    # Sort critical alerts first.

    alerts.sort(

        key=lambda alert: SEVERITY_LEVELS[
            alert["severity"]
        ],

        reverse=True
    )

    print_alerts(alerts)

    
    # INCIDENT GENERATION
   

    print("\n[7] Generating monitoring incident...")

    incident = generate_incident(

        alerts,

        monitoring,

        combined_analysis,

        drift_summary
    )

    if incident:

        print(
            f"Incident ID: "
            f"{incident['incident_id']}"
        )

        print(
            f"Incident severity: "
            f"{incident['severity']}"
        )

    else:

        print("No incident generated.")

    
    # SUMMARY GENERATION
    

    summary = generate_summary(

        alerts,

        incident,

        combined_analysis,

        monitoring,

        drift_summary
    )

    # VISUALIZATION


    print("\n[8] Generating anomaly visualizations...")

    plot_alert_severity(
        summary
    )

    plot_alert_categories(
        summary
    )

    plot_feature_anomalies(
        drift_results
    )

   
    # SAVE REPORTS
  

    print("\n[9] Saving reports...")

    summary["execution_time_seconds"] = round(

        time.perf_counter() - start_time,

        2
    )

    save_reports(

        alerts,

        incident,

        summary
    )

   
    # MLFLOW TRACKING
  

    print("\n[10] Logging results to MLflow...")

    try:

        log_to_mlflow(
            summary
        )

        summary["mlflow_logging_status"] = (

            "SUCCESS"
            if ENABLE_MLFLOW
            else "DISABLED"
        )

    except Exception as error:

        summary["mlflow_logging_status"] = (
            "FAILED"
        )

        print(
            f"MLflow logging warning: {error}"
        )

        print(
            "Local reports are still available."
        )

    # FINAL SUMMARY
  

    summary["execution_time_seconds"] = round(

        time.perf_counter() - start_time,

        2
    )

    save_json(

        summary,

        "anomaly_summary.json"
    )

    print("\n" + "=" * 65)

    print("PHASE 7 COMPLETE")

    print("=" * 65)

    print(
        f"Selected model: "
        f"{summary['selected_model']}"
    )

    print(
        f"Overall system status: "
        f"{summary['overall_status']}"
    )

    print(
        f"Total alerts: "
        f"{summary['total_alerts']}"
    )

    print(
        f"Critical alerts: "
        f"{summary['critical_alerts']}"
    )

    print(
        f"Warning alerts: "
        f"{summary['warning_alerts']}"
    )

    print(
        f"Combined condition: "
        f"{combined_analysis['condition']}"
    )

    print(
        f"Incident generated: "
        f"{summary['incident_generated']}"
    )

    print(
        f"MLflow logging: "
        f"{summary['mlflow_logging_status']}"
    )

    print(
        f"Execution time: "
        f"{summary['execution_time_seconds']} seconds"
    )

    print(
        f"Reports directory: {REPORT_DIR}"
    )

    print(
        "\nAnomaly detection completed successfully."
    )


if __name__ == "__main__":

    main()
