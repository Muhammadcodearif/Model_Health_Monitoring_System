
import os
from pathlib import Path
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


APP_TITLE = "GenAI ML Monitoring Platform"

APP_ICON = "📊"

API_BASE_URL = os.getenv(
    "DASHBOARD_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

API_TIMEOUT = 30

CACHE_TTL = 30

PAGE_SIZE = 500


SEVERITY_COLORS = {
    "NORMAL": "#22c55e",
    "WARNING": "#f59e0b",
    "CRITICAL": "#ef4444"
}

RISK_COLORS = {
    "LOW": "#22c55e",
    "MEDIUM": "#f59e0b",
    "HIGH": "#ef4444"
}

DATASET_LABELS = {
    "validation": "Validation",
    "original_production": "Original Production",
    "drifted_production": "Drifted Production"
}

PERFORMANCE_METRICS = {
    "accuracy": "Accuracy",
    "precision_score": "Precision",
    "recall": "Recall",
    "f1_score": "F1 Score",
    "roc_auc": "ROC-AUC",
    "average_precision": "Average Precision",
    "error_rate": "Error Rate"
}

NAVIGATION = [
    "Overview",
    "Data Drift",
    "Model Performance",
    "Prediction Drift",
    "Alerts",
    "Incidents",
    "GenAI Insights",
    "Monitoring History"
]
