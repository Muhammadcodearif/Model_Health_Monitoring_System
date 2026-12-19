
import json
import uuid
import time
import hashlib
from pathlib import Path

from sqlalchemy import text

from database import (
    engine,
    initialize_database
)



# 1. PATH CONFIGURATION


BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR = BASE_DIR / "models"

FILES = {

    "metadata":
        MODEL_DIR / "model_metadata.json",

    "drift":
        REPORT_DIR / "production_drift_report.json",

    "drift_summary":
        REPORT_DIR / "drift_summary.json",

    "monitoring":
        REPORT_DIR / "model_monitoring_summary.json",

    "anomaly":
        REPORT_DIR / "anomaly_summary.json",

    "alerts":
        REPORT_DIR / "alerts.json",

    "incidents":
        REPORT_DIR / "incidents.json"
}



# 2. LOAD REPORTS


def load_reports():

    reports = {}

    for name, path in FILES.items():

        if not path.exists():

            raise FileNotFoundError(
                f"Missing required file: {path}"
            )

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            reports[name] = json.load(file)

        print(f"[OK] Loaded: {path.name}")

    return reports


def json_string(data):

    return json.dumps(
        data,
        ensure_ascii=False,
        allow_nan=False
    )



# 3. GENERATE MONITORING RUN HASH


def generate_source_hash(reports, model_version):

    payload = json.dumps(
        {
            "reports": reports,
            "model_version": model_version
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def get_model_version():

    model_file = (
        MODEL_DIR / "credit_risk_model.pkl"
    )

    if not model_file.exists():

        raise FileNotFoundError(model_file)

    digest = hashlib.sha256()

    with open(model_file, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


# 4. STORE MODEL INFORMATION


def store_model(connection, metadata, version):

    metrics = metadata["selected_model_metrics"]

    query = text("""
        INSERT INTO models (
            model_name,
            model_version,
            threshold,
            accuracy,
            precision_score,
            recall,
            f1_score,
            roc_auc,
            metadata
        )
        VALUES (
            :model_name,
            :model_version,
            :threshold,
            :accuracy,
            :precision,
            :recall,
            :f1_score,
            :auc,
            CAST(:metadata AS JSONB)
        )
        ON CONFLICT (model_name, model_version)
        DO UPDATE SET
            metadata = EXCLUDED.metadata,
            threshold = EXCLUDED.threshold,
            accuracy = EXCLUDED.accuracy,
            precision_score = EXCLUDED.precision_score,
            recall = EXCLUDED.recall,
            f1_score = EXCLUDED.f1_score,
            roc_auc = EXCLUDED.roc_auc
        RETURNING model_id
    """)

    model_id = connection.execute(
        query,
        {
            "model_name": metadata["selected_model"],
            "model_version": version,
            "threshold": metadata["threshold"],
            "accuracy": metrics.get("accuracy"),
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "f1_score": metrics.get("f1_score"),
            "auc": metrics.get("auc"),
            "metadata": json_string(metadata)
        }
    ).scalar_one()

    print(f"Model ID: {model_id}")

    return model_id



# 5. CREATE MONITORING RUN


def create_monitoring_run(
    connection,
    model_id,
    source_hash,
    reports
):

    run_id = str(uuid.uuid4())

    summary = reports["anomaly"]

    query = text("""
        INSERT INTO monitoring_runs (
            run_id,
            model_id,
            source_hash,
            overall_status,
            total_alerts,
            critical_alerts,
            warning_alerts,
            condition,
            summary,
            monitored_at
        )
        VALUES (
            :run_id,
            :model_id,
            :source_hash,
            :overall_status,
            :total_alerts,
            :critical_alerts,
            :warning_alerts,
            :condition,
            CAST(:summary AS JSONB),
            :monitored_at
        )
        ON CONFLICT (source_hash)
        DO NOTHING
        RETURNING run_id
    """)

    result = connection.execute(
        query,
        {
            "run_id": run_id,
            "model_id": model_id,
            "source_hash": source_hash,
            "overall_status":
                summary["overall_status"],
            "total_alerts":
                summary["total_alerts"],
            "critical_alerts":
                summary["critical_alerts"],
            "warning_alerts":
                summary["warning_alerts"],
            "condition":
                summary["combined_analysis"]["condition"],
            "summary": json_string({
                "anomaly": summary,
                "drift": reports["drift_summary"],
                "monitoring": reports["monitoring"]
            }),
            "monitored_at": summary["timestamp"]
        }
    ).scalar_one_or_none()

    if result is None:

        return None

    return str(result)



# 6. STORE FEATURE DRIFT RESULTS


def store_drift_results(
    connection,
    run_id,
    drift_results
):

    query = text("""
        INSERT INTO drift_results (
            run_id,
            feature,
            psi,
            jsd,
            p_value,
            severity,
            details
        )
        VALUES (
            :run_id,
            :feature,
            :psi,
            :jsd,
            :p_value,
            :severity,
            CAST(:details AS JSONB)
        )
    """)

    rows = []

    for result in drift_results:

        rows.append({
            "run_id": run_id,
            "feature": result["feature"],
            "psi": result.get("psi"),
            "jsd": result.get("jsd"),
            "p_value": result.get(
                "adjusted_p_value",
                result.get("p_value")
            ),
            "severity": result.get(
                "severity",
                result.get("overall_severity")
            ),
            "details": json_string(result)
        })

    if rows:

        connection.execute(query, rows)

    print(f"Drift results stored: {len(rows)}")


# 7. STORE PERFORMANCE METRICS


def store_performance_metrics(
    connection,
    run_id,
    monitoring
):

    query = text("""
        INSERT INTO performance_metrics (
            run_id,
            dataset,
            accuracy,
            precision_score,
            recall,
            f1_score,
            roc_auc,
            error_rate,
            average_precision,
            log_loss,
            brier_score,
            details
        )
        VALUES (
            :run_id,
            :dataset,
            :accuracy,
            :precision,
            :recall,
            :f1_score,
            :auc,
            :error_rate,
            :average_precision,
            :log_loss,
            :brier_score,
            CAST(:details AS JSONB)
        )
    """)

    rows = []

    for dataset, metrics in (
        monitoring["performance_metrics"].items()
    ):

        if metrics is None:
            continue

        rows.append({

            "run_id": run_id,
            "dataset": dataset,
            "accuracy": metrics.get("accuracy"),
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "f1_score": metrics.get("f1_score"),
            "auc": metrics.get("auc"),
            "error_rate": metrics.get("error_rate"),
            "average_precision":
                metrics.get("average_precision"),
            "log_loss": metrics.get("log_loss"),
            "brier_score": metrics.get("brier_score"),
            "details": json_string(metrics)
        })

    if rows:

        connection.execute(query, rows)

    print(f"Performance records stored: {len(rows)}")



# 8. STORE PREDICTION DRIFT


def store_prediction_drift(
    connection,
    run_id,
    monitoring
):

    query = text("""
        INSERT INTO prediction_drift (
            run_id,
            comparison,
            probability_psi,
            probability_jsd,
            prediction_psi,
            prediction_jsd,
            default_rate_change,
            severity,
            details
        )
        VALUES (
            :run_id,
            :comparison,
            :probability_psi,
            :probability_jsd,
            :prediction_psi,
            :prediction_jsd,
            :default_rate_change,
            :severity,
            CAST(:details AS JSONB)
        )
    """)

    rows = []

    for result in monitoring["prediction_drift"]:

        rows.append({

            "run_id": run_id,
            "comparison": result["comparison"],
            "probability_psi":
                result.get("probability_psi"),
            "probability_jsd":
                result.get("probability_jsd"),
            "prediction_psi":
                result.get("prediction_psi"),
            "prediction_jsd":
                result.get("prediction_jsd"),
            "default_rate_change":
                result.get("default_rate_change"),
            "severity": result.get("severity"),
            "details": json_string(result)
        })

    if rows:

        connection.execute(query, rows)

    print(f"Prediction drift records stored: {len(rows)}")



# 9. STORE ALERTS


def store_alerts(
    connection,
    run_id,
    alerts
):

    query = text("""
        INSERT INTO alerts (
            alert_id,
            run_id,
            fingerprint,
            category,
            severity,
            title,
            description,
            feature,
            metric,
            observed_value,
            recommendation,
            status,
            evidence,
            detected_at
        )
        VALUES (
            :alert_id,
            :run_id,
            :fingerprint,
            :category,
            :severity,
            :title,
            :description,
            :feature,
            :metric,
            :observed_value,
            :recommendation,
            :status,
            CAST(:evidence AS JSONB),
            :detected_at
        )
    """)

    rows = []

    for alert in alerts:

        rows.append({

            "alert_id": alert["alert_id"],
            "run_id": run_id,
            "fingerprint": alert.get("fingerprint"),
            "category": alert["category"],
            "severity": alert["severity"],
            "title": alert["title"],
            "description": alert.get("description"),
            "feature": alert.get("feature"),
            "metric": alert.get("metric"),
            "observed_value":
                alert.get("observed_value"),
            "recommendation":
                alert.get("recommendation"),
            "status": alert.get("status", "OPEN"),
            "evidence":
                json_string(alert.get("evidence", {})),
            "detected_at": alert.get("timestamp")
        })

    if rows:

        connection.execute(query, rows)

    print(f"Alerts stored: {len(rows)}")



# 10. STORE INCIDENTS


def store_incidents(
    connection,
    run_id,
    incidents
):

    query = text("""
        INSERT INTO incidents (
            incident_id,
            run_id,
            title,
            severity,
            status,
            model_name,
            condition,
            description,
            alert_count,
            root_cause,
            resolution,
            details,
            detected_at,
            resolved_at
        )
        VALUES (
            :incident_id,
            :run_id,
            :title,
            :severity,
            :status,
            :model_name,
            :condition,
            :description,
            :alert_count,
            :root_cause,
            :resolution,
            CAST(:details AS JSONB),
            :detected_at,
            :resolved_at
        )
    """)

    rows = []

    for incident in incidents:

        rows.append({

            "incident_id": incident["incident_id"],
            "run_id": run_id,
            "title": incident["title"],
            "severity": incident["severity"],
            "status": incident.get("status", "OPEN"),
            "model_name": incident.get("model"),
            "condition": incident.get("condition"),
            "description":
                incident.get("description"),
            "alert_count":
                incident.get("alert_count", 0),
            "root_cause":
                incident.get("root_cause"),
            "resolution":
                incident.get("resolution"),
            "details": json_string(incident),
            "detected_at":
                incident.get("timestamp"),
            "resolved_at":
                incident.get("resolved_at")
        })

    if rows:

        connection.execute(query, rows)

    print(f"Incidents stored: {len(rows)}")



# 11. DISPLAY DATABASE STATISTICS


def display_database_statistics():

    tables = [

        "models",
        "monitoring_runs",
        "drift_results",
        "performance_metrics",
        "prediction_drift",
        "alerts",
        "incidents",
        "ai_reports"
    ]

    print("\nDATABASE STATISTICS")
    print("-" * 50)

    with engine.connect() as connection:

        for table in tables:

            count = connection.execute(
                text(f"SELECT COUNT(*) FROM {table}")
            ).scalar_one()

            print(f"{table:25s}: {count}")


# 12. MAIN FUNCTION


def main():

    start_time = time.perf_counter()

    print("=" * 65)
    print("MONITORING DATABASE STORAGE ENGINE")
    print("=" * 65)

    print("\n[1] Initializing database...")

    initialize_database()

    print("\n[2] Loading monitoring reports...")

    reports = load_reports()

    version = get_model_version()

    source_hash = generate_source_hash(
        reports,
        version
    )

    print("\n[3] Checking report consistency...")

    selected_model = reports["metadata"]["selected_model"]

    if selected_model != reports["monitoring"]["selected_model"]:

        raise ValueError(
            "Model metadata and monitoring model do not match."
        )

    if selected_model != reports["anomaly"]["selected_model"]:

        raise ValueError(
            "Anomaly report and model metadata do not match."
        )

    print("\n[4] Storing monitoring results...")

    # All database inserts are executed inside
    # one transaction. An exception triggers rollback.

    with engine.begin() as connection:

        model_id = store_model(
            connection,
            reports["metadata"],
            version
        )

        run_id = create_monitoring_run(
            connection,
            model_id,
            source_hash,
            reports
        )

        if run_id is None:

            print(
                "These monitoring reports are already stored."
            )

        else:

            print(f"Monitoring run ID: {run_id}")

            store_drift_results(
                connection,
                run_id,
                reports["drift"]
            )

            store_performance_metrics(
                connection,
                run_id,
                reports["monitoring"]
            )

            store_prediction_drift(
                connection,
                run_id,
                reports["monitoring"]
            )

            store_alerts(
                connection,
                run_id,
                reports["alerts"]
            )

            store_incidents(
                connection,
                run_id,
                reports["incidents"]
            )

    print("\n[5] Database transaction committed.")

    display_database_statistics()

    elapsed_time = time.perf_counter() - start_time

    print("\n" + "=" * 65)
    print("PHASE 8 COMPLETE")
    print("=" * 65)

    print(f"Selected model: {selected_model}")

    print(
        f"Overall status: "
        f"{reports['anomaly']['overall_status']}"
    )

    print(f"Execution time: {elapsed_time:.2f} seconds")

    print("Database storage completed successfully.")


if __name__ == "__main__":

    main()
