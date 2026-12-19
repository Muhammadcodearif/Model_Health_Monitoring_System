
import os
from pathlib import Path

from dotenv import load_dotenv

from sqlalchemy import (
    create_engine,
    text,
    URL
)

from sqlalchemy.orm import sessionmaker


# 1. DATABASE CONFIGURATION

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

DATABASE_URL = URL.create(
    drivername="postgresql+psycopg",
    username=os.getenv("DB_USER", "postgres"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", "5432")),
    database=os.getenv("DB_NAME", "ml_monitoring")
)



# 2. DATABASE ENGINE

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
    connect_args={"connect_timeout": 10}
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False
)



# 3. DATABASE CONNECTION TEST


def test_connection():

    with engine.connect() as connection:

        version = connection.execute(
            text("SELECT version()")
        ).scalar()

        print("PostgreSQL connection successful.")
        print(version)



# 4. DATABASE SCHEMA


TABLES = {

    "models": """
        CREATE TABLE IF NOT EXISTS models (
            model_id BIGSERIAL PRIMARY KEY,
            model_name VARCHAR(100) NOT NULL,
            model_version VARCHAR(100) NOT NULL,
            threshold DOUBLE PRECISION,
            accuracy DOUBLE PRECISION,
            precision_score DOUBLE PRECISION,
            recall DOUBLE PRECISION,
            f1_score DOUBLE PRECISION,
            roc_auc DOUBLE PRECISION,
            metadata JSONB NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW(),
            UNIQUE(model_name, model_version)
        )
    """,

    "monitoring_runs": """
        CREATE TABLE IF NOT EXISTS monitoring_runs (
            run_id UUID PRIMARY KEY,
            model_id BIGINT NOT NULL
                REFERENCES models(model_id),
            source_hash VARCHAR(64) UNIQUE NOT NULL,
            overall_status VARCHAR(20) NOT NULL
                CHECK (
                    overall_status IN (
                        'NORMAL', 'WARNING', 'CRITICAL'
                    )
                ),
            total_alerts INTEGER DEFAULT 0,
            critical_alerts INTEGER DEFAULT 0,
            warning_alerts INTEGER DEFAULT 0,
            condition VARCHAR(100),
            summary JSONB NOT NULL,
            monitored_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )
    """,

    "drift_results": """
        CREATE TABLE IF NOT EXISTS drift_results (
            drift_id BIGSERIAL PRIMARY KEY,
            run_id UUID NOT NULL
                REFERENCES monitoring_runs(run_id)
                ON DELETE CASCADE,
            feature VARCHAR(150) NOT NULL,
            psi DOUBLE PRECISION,
            jsd DOUBLE PRECISION,
            p_value DOUBLE PRECISION,
            severity VARCHAR(20),
            details JSONB NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )
    """,

    "performance_metrics": """
        CREATE TABLE IF NOT EXISTS performance_metrics (
            performance_id BIGSERIAL PRIMARY KEY,
            run_id UUID NOT NULL
                REFERENCES monitoring_runs(run_id)
                ON DELETE CASCADE,
            dataset VARCHAR(100) NOT NULL,
            accuracy DOUBLE PRECISION,
            precision_score DOUBLE PRECISION,
            recall DOUBLE PRECISION,
            f1_score DOUBLE PRECISION,
            roc_auc DOUBLE PRECISION,
            error_rate DOUBLE PRECISION,
            average_precision DOUBLE PRECISION,
            log_loss DOUBLE PRECISION,
            brier_score DOUBLE PRECISION,
            details JSONB NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW(),
            UNIQUE(run_id, dataset)
        )
    """,

    "prediction_drift": """
        CREATE TABLE IF NOT EXISTS prediction_drift (
            prediction_drift_id BIGSERIAL PRIMARY KEY,
            run_id UUID NOT NULL
                REFERENCES monitoring_runs(run_id)
                ON DELETE CASCADE,
            comparison VARCHAR(100) NOT NULL,
            probability_psi DOUBLE PRECISION,
            probability_jsd DOUBLE PRECISION,
            prediction_psi DOUBLE PRECISION,
            prediction_jsd DOUBLE PRECISION,
            default_rate_change DOUBLE PRECISION,
            severity VARCHAR(20),
            details JSONB NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )
    """,

    "alerts": """
        CREATE TABLE IF NOT EXISTS alerts (
            alert_id UUID PRIMARY KEY,
            run_id UUID NOT NULL
                REFERENCES monitoring_runs(run_id)
                ON DELETE CASCADE,
            fingerprint VARCHAR(100),
            category VARCHAR(100),
            severity VARCHAR(20) NOT NULL,
            title TEXT NOT NULL,
            description TEXT,
            feature VARCHAR(150),
            metric VARCHAR(100),
            observed_value DOUBLE PRECISION,
            recommendation TEXT,
            status VARCHAR(20) DEFAULT 'OPEN',
            evidence JSONB,
            detected_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )
    """,

    "incidents": """
        CREATE TABLE IF NOT EXISTS incidents (
            incident_id UUID PRIMARY KEY,
            run_id UUID NOT NULL
                REFERENCES monitoring_runs(run_id)
                ON DELETE CASCADE,
            title TEXT NOT NULL,
            severity VARCHAR(20),
            status VARCHAR(20) DEFAULT 'OPEN',
            model_name VARCHAR(100),
            condition VARCHAR(100),
            description TEXT,
            alert_count INTEGER DEFAULT 0,
            root_cause TEXT,
            resolution TEXT,
            details JSONB NOT NULL,
            detected_at TIMESTAMPTZ,
            resolved_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )
    """,

    "ai_reports": """
        CREATE TABLE IF NOT EXISTS ai_reports (
            report_id UUID PRIMARY KEY,
            incident_id UUID NOT NULL
                REFERENCES incidents(incident_id)
                ON DELETE CASCADE,
            llm_provider VARCHAR(100),
            llm_model VARCHAR(100),
            root_cause TEXT,
            risk_assessment TEXT,
            recommendations JSONB,
            retrieved_incidents JSONB,
            full_report JSONB,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )
    """
}



# 5. DATABASE INDEXES


INDEXES = [

    """
    CREATE INDEX IF NOT EXISTS idx_runs_created
    ON monitoring_runs(created_at DESC)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_drift_run
    ON drift_results(run_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_drift_feature
    ON drift_results(feature)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_performance_run
    ON performance_metrics(run_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_prediction_run
    ON prediction_drift(run_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_alerts_run
    ON alerts(run_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_alerts_severity
    ON alerts(severity)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_alerts_fingerprint
    ON alerts(fingerprint)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_incidents_run
    ON incidents(run_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_incidents_status
    ON incidents(status)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_ai_incident
    ON ai_reports(incident_id)
    """
]



# 6. CREATE TABLES


def initialize_database():

    with engine.begin() as connection:

        for table_name, query in TABLES.items():

            connection.execute(text(query))

            print(f"[OK] Table: {table_name}")

        for query in INDEXES:

            connection.execute(text(query))

    print("\nDatabase tables and indexes initialized.")



# 7. DATABASE SESSION


def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()



# 8. MAIN FUNCTION


if __name__ == "__main__":

    print("=" * 60)
    print("POSTGRESQL DATABASE INITIALIZATION")
    print("=" * 60)

    test_connection()

    initialize_database()

    print("\nDatabase initialization completed.")
