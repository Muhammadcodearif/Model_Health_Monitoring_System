
from uuid import UUID

from fastapi import HTTPException

from sqlalchemy import text

from scripts.database import engine


# ============================================================
# 1. GENERIC DATABASE OPERATIONS
# ============================================================

def fetch_all(query, parameters=None):

    with engine.connect() as connection:

        results = connection.execute(

            text(query),

            parameters or {}

        ).mappings().all()

    return [
        dict(row)
        for row in results
    ]


def fetch_one(query, parameters=None):

    with engine.connect() as connection:

        result = connection.execute(

            text(query),

            parameters or {}

        ).mappings().first()

    return dict(result) if result else None


def fetch_scalar(query, parameters=None):

    with engine.connect() as connection:

        return connection.execute(

            text(query),

            parameters or {}

        ).scalar()


# ============================================================
# 2. PAGINATION
# ============================================================

def paginate(
    query,
    parameters=None,
    limit=100,
    offset=0
):

    parameters = dict(parameters or {})

    count_query = f"""
        SELECT COUNT(*)
        FROM ({query}) AS filtered_results
    """

    page_query = f"""
        {query}
        LIMIT :page_limit
        OFFSET :page_offset
    """

    with engine.connect() as connection:

        with connection.begin():

            total = connection.execute(

                text(count_query),

                parameters

            ).scalar_one()

            page_parameters = {

                **parameters,

                "page_limit": limit,

                "page_offset": offset
            }

            rows = connection.execute(

                text(page_query),

                page_parameters

            ).mappings().all()

    data = [
        dict(row)
        for row in rows
    ]

    return {

        "status": "SUCCESS",

        "count": len(data),

        "total": total,

        "limit": limit,

        "offset": offset,

        "data": data
    }


# ============================================================
# 3. DATABASE HEALTH
# ============================================================

def check_database():

    result = fetch_scalar(
        "SELECT 1"
    )

    return result == 1


# ============================================================
# 4. MONITORING RUNS
# ============================================================

def get_latest_run():

    return fetch_one("""
        SELECT *
        FROM monitoring_runs
        ORDER BY monitored_at DESC NULLS LAST,
                 created_at DESC,
                 run_id DESC
        LIMIT 1
    """)


def get_monitoring_run(run_id):

    return fetch_one("""

        SELECT *
        FROM monitoring_runs
        WHERE run_id = :run_id

    """, {

        "run_id": run_id
    })


def resolve_run_id(run_id=None):

    if run_id is not None:

        run = get_monitoring_run(run_id)

        if run is None:

            raise HTTPException(

                status_code=404,

                detail="Monitoring run not found."
            )

        return run["run_id"]

    latest_run = get_latest_run()

    if latest_run is None:

        raise HTTPException(

            status_code=404,

            detail="No monitoring runs available."
        )

    return latest_run["run_id"]


# ============================================================
# 5. MODEL INFORMATION
# ============================================================

def get_models(limit=100, offset=0):

    return paginate("""

        SELECT *
        FROM models
        ORDER BY created_at DESC,
                 model_id DESC

    """, limit=limit, offset=offset)


def get_model(model_id):

    return fetch_one("""

        SELECT *
        FROM models
        WHERE model_id = :model_id

    """, {

        "model_id": model_id
    })


# ============================================================
# 6. DRIFT RESULTS
# ============================================================

def get_drift_results(
    run_id,
    severity=None,
    feature=None,
    limit=100,
    offset=0
):

    query = """
        SELECT *
        FROM drift_results
        WHERE run_id = :run_id
    """

    parameters = {
        "run_id": run_id
    }

    if severity:

        query += " AND severity = :severity"

        parameters["severity"] = severity

    if feature:

        query += " AND feature = :feature"

        parameters["feature"] = feature

    query += """
        ORDER BY
            CASE severity
                WHEN 'CRITICAL' THEN 1
                WHEN 'WARNING' THEN 2
                ELSE 3
            END,
            psi DESC NULLS LAST,
            drift_id
    """

    return paginate(

        query,

        parameters,

        limit,

        offset
    )


def get_drift_summary(run_id):

    return fetch_one("""

        SELECT

            COUNT(*) AS total_features,

            COUNT(*) FILTER (
                WHERE severity = 'NORMAL'
            ) AS normal_features,

            COUNT(*) FILTER (
                WHERE severity = 'WARNING'
            ) AS warning_features,

            COUNT(*) FILTER (
                WHERE severity = 'CRITICAL'
            ) AS critical_features,

            COUNT(*) FILTER (
                WHERE severity IN (
                    'WARNING', 'CRITICAL'
                )
            ) AS drifted_features,

            AVG(psi) AS average_psi,

            AVG(jsd) AS average_jsd,

            MAX(psi) AS maximum_psi,

            MAX(jsd) AS maximum_jsd

        FROM drift_results

        WHERE run_id = :run_id

    """, {

        "run_id": run_id
    })


# ============================================================
# 7. PERFORMANCE METRICS
# ============================================================

def get_performance_metrics(
    run_id,
    dataset=None,
    limit=100,
    offset=0
):

    query = """
        SELECT *
        FROM performance_metrics
        WHERE run_id = :run_id
    """

    parameters = {
        "run_id": run_id
    }

    if dataset:

        query += " AND dataset = :dataset"

        parameters["dataset"] = dataset

    query += """
        ORDER BY
            CASE dataset
                WHEN 'validation' THEN 1
                WHEN 'original_production' THEN 2
                WHEN 'drifted_production' THEN 3
                ELSE 4
            END,
            performance_id
    """

    return paginate(

        query,

        parameters,

        limit,

        offset
    )


# ============================================================
# 8. PREDICTION DRIFT
# ============================================================

def get_prediction_drift(
    run_id,
    severity=None,
    limit=100,
    offset=0
):

    query = """
        SELECT *
        FROM prediction_drift
        WHERE run_id = :run_id
    """

    parameters = {
        "run_id": run_id
    }

    if severity:

        query += " AND severity = :severity"

        parameters["severity"] = severity

    query += """
        ORDER BY comparison,
                 prediction_drift_id
    """

    return paginate(

        query,

        parameters,

        limit,

        offset
    )


# ============================================================
# 9. ALERTS
# ============================================================

def get_alerts(
    run_id,
    severity=None,
    category=None,
    status=None,
    limit=100,
    offset=0
):

    query = """
        SELECT *
        FROM alerts
        WHERE run_id = :run_id
    """

    parameters = {
        "run_id": run_id
    }

    if severity:

        query += " AND severity = :severity"

        parameters["severity"] = severity

    if category:

        query += " AND category = :category"

        parameters["category"] = category

    if status:

        query += " AND status = :status"

        parameters["status"] = status

    query += """
        ORDER BY
            CASE severity
                WHEN 'CRITICAL' THEN 1
                WHEN 'WARNING' THEN 2
                ELSE 3
            END,
            detected_at DESC NULLS LAST,
            alert_id
    """

    return paginate(

        query,

        parameters,

        limit,

        offset
    )


def get_alert_summary(run_id):

    return fetch_one("""

        SELECT

            COUNT(*) AS total_alerts,

            COUNT(*) FILTER (
                WHERE severity = 'CRITICAL'
            ) AS critical_alerts,

            COUNT(*) FILTER (
                WHERE severity = 'WARNING'
            ) AS warning_alerts,

            COUNT(*) FILTER (
                WHERE status = 'OPEN'
            ) AS open_alerts,

            COUNT(*) FILTER (
                WHERE status = 'RESOLVED'
            ) AS resolved_alerts

        FROM alerts

        WHERE run_id = :run_id

    """, {

        "run_id": run_id
    })


# ============================================================
# 10. INCIDENTS
# ============================================================

def get_incidents(
    run_id=None,
    severity=None,
    status=None,
    limit=100,
    offset=0
):

    query = """
        SELECT *
        FROM incidents
        WHERE 1 = 1
    """

    parameters = {}

    if run_id is not None:

        query += " AND run_id = :run_id"

        parameters["run_id"] = run_id

    if severity:

        query += " AND severity = :severity"

        parameters["severity"] = severity

    if status:

        query += " AND status = :status"

        parameters["status"] = status

    query += """
        ORDER BY detected_at DESC NULLS LAST,
                 created_at DESC,
                 incident_id DESC
    """

    return paginate(

        query,

        parameters,

        limit,

        offset
    )


def get_incident(incident_id):

    return fetch_one("""

        SELECT *
        FROM incidents
        WHERE incident_id = :incident_id

    """, {

        "incident_id": incident_id
    })


# ============================================================
# 11. AI REPORTS
# ============================================================

def get_ai_reports(
    incident_id=None,
    run_id=None,
    limit=100,
    offset=0
):

    query = """
        SELECT
            a.*,
            i.run_id,
            i.severity AS incident_severity,
            i.status AS incident_status
        FROM ai_reports a
        JOIN incidents i
            ON a.incident_id = i.incident_id
        WHERE 1 = 1
    """

    parameters = {}

    if incident_id is not None:

        query += """
            AND a.incident_id = :incident_id
        """

        parameters["incident_id"] = incident_id

    if run_id is not None:

        query += " AND i.run_id = :run_id"

        parameters["run_id"] = run_id

    query += """
        ORDER BY a.created_at DESC,
                 a.report_id DESC
    """

    return paginate(

        query,

        parameters,

        limit,

        offset
    )


def get_latest_ai_report(run_id):

    return fetch_one("""

        SELECT
            a.*,
            i.run_id,
            i.severity AS incident_severity
        FROM ai_reports a
        JOIN incidents i
            ON a.incident_id = i.incident_id
        WHERE i.run_id = :run_id
        ORDER BY a.created_at DESC,
                 a.report_id DESC
        LIMIT 1

    """, {

        "run_id": run_id
    })


def get_ai_report(report_id):

    return fetch_one("""

        SELECT
            a.*,
            i.run_id
        FROM ai_reports a
        JOIN incidents i
            ON a.incident_id = i.incident_id
        WHERE a.report_id = :report_id

    """, {

        "report_id": report_id
    })


# ============================================================
# 12. MONITORING HISTORY
# ============================================================

def get_monitoring_runs(
    severity=None,
    limit=100,
    offset=0
):

    query = """
        SELECT
            r.*,
            m.model_name,
            m.model_version
        FROM monitoring_runs r
        JOIN models m
            ON r.model_id = m.model_id
        WHERE 1 = 1
    """

    parameters = {}

    if severity:

        query += """
            AND r.overall_status = :severity
        """

        parameters["severity"] = severity

    query += """
        ORDER BY r.monitored_at DESC NULLS LAST,
                 r.created_at DESC,
                 r.run_id DESC
    """

    return paginate(

        query,

        parameters,

        limit,

        offset
    )


# ============================================================
# 13. GLOBAL SYSTEM STATISTICS
# ============================================================

def get_system_statistics():

    return fetch_one("""

        SELECT

            (SELECT COUNT(*) FROM models)
                AS total_models,

            (SELECT COUNT(*) FROM monitoring_runs)
                AS total_monitoring_runs,

            (SELECT COUNT(*) FROM incidents)
                AS total_incidents,

            (SELECT COUNT(*) FROM incidents
                WHERE status = 'OPEN')
                AS open_incidents,

            (SELECT COUNT(*) FROM ai_reports)
                AS total_ai_reports

    """)


# ============================================================
# 14. DASHBOARD SUMMARY
# ============================================================

def get_dashboard_summary(run_id=None):

    run_id = resolve_run_id(run_id)

    monitoring_run = get_monitoring_run(run_id)

    model = get_model(
        monitoring_run["model_id"]
    )

    drift = get_drift_summary(run_id)

    performance = get_performance_metrics(
        run_id
    )["data"]

    prediction_drift = get_prediction_drift(
        run_id
    )["data"]

    alerts = get_alert_summary(run_id)

    incidents = get_incidents(
        run_id=run_id,
        limit=10
    )["data"]

    ai_report = get_latest_ai_report(
        run_id
    )

    total_features = drift["total_features"]

    drift_percentage = (

        drift["drifted_features"]
        / total_features * 100

        if total_features else 0
    )

    drift["drift_percentage"] = round(
        drift_percentage,
        2
    )

    return {

        "run_id": run_id,

        "overall_status":
            monitoring_run["overall_status"],

        "monitored_at":
            monitoring_run["monitored_at"],

        "model": model,

        "monitoring_run": monitoring_run,

        "drift_summary": drift,

        "performance_metrics": performance,

        "prediction_drift": prediction_drift,

        "alert_summary": alerts,

        "incidents": incidents,

        "ai_insights": ai_report,

        "ai_insights_available":
            ai_report is not None,

        "system_statistics":
            get_system_statistics()
    }
