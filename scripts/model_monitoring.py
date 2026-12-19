
import json
import time
from pathlib import Path
from datetime import datetime, timezone

import joblib
import mlflow
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    log_loss,
    brier_score_loss
)

from drift_detection import (
    numerical_distributions,
    calculate_psi,
    calculate_jsd,
    classify_overall_severity
)



# 1. PATH CONFIGURATION


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

MODEL_DIR = BASE_DIR / "models"

REPORT_DIR = BASE_DIR / "reports"

PLOT_DIR = REPORT_DIR / "model_monitoring_plots"

MODEL_FILE = MODEL_DIR / "credit_risk_model.pkl"

METADATA_FILE = MODEL_DIR / "model_metadata.json"

REFERENCE_FILE = DATA_DIR / "reference.csv"

ORIGINAL_FILE = DATA_DIR / "production_original.csv"

PRODUCTION_FILE = DATA_DIR / "production.csv"

MLFLOW_DB = BASE_DIR / "mlflow.db"

EXPERIMENT_NAME = "Credit Risk Model Monitoring"

ENABLE_MLFLOW = True



# 2. MONITORING CONFIGURATION

# Absolute performance degradation thresholds.
# 0.02 means a decline of 2 percentage points.

WARNING_DROP = 0.02

CRITICAL_DROP = 0.05

SEVERITY_LEVELS = {
    "NORMAL": 0,
    "WARNING": 1,
    "CRITICAL": 2
}

HIGHER_IS_BETTER = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "auc",
    "average_precision"
]

LOWER_IS_BETTER = [
    "error_rate",
    "log_loss",
    "brier_score"
]



# 3. LOAD MODEL AND METADATA


def load_model_and_metadata():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    if not METADATA_FILE.exists():
        raise FileNotFoundError(METADATA_FILE)

    # Load only trusted locally generated model files.
    model = joblib.load(MODEL_FILE)

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    required_keys = [
        "selected_model",
        "features",
        "target_column",
        "threshold",
        "selected_model_metrics"
    ]

    for key in required_keys:

        if key not in metadata:
            raise ValueError(
                f"Missing metadata key: {key}"
            )

    threshold = float(metadata["threshold"])

    if not 0 < threshold < 1:
        raise ValueError("Invalid prediction threshold.")

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "Model does not support predict_proba."
        )

    print(
        f"Selected model: "
        f"{metadata['selected_model']}"
    )

    print(f"Prediction threshold: {threshold}")

    print(
        f"Required raw features: "
        f"{len(metadata['features'])}"
    )

    return model, metadata


# 4. LOAD DATASET


def load_dataset(file_path):

    if not file_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError(
            f"Empty dataset: {file_path}"
        )

    print(
        f"Loaded {file_path.name}: {df.shape}"
    )

    return df



# 5. VALIDATE AND PREPARE DATA


def prepare_dataset(df, metadata):

    features = metadata["features"]

    target = metadata["target_column"]

    missing_features = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )

    X = df[features].copy()

    X = X.apply(
        pd.to_numeric,
        errors="raise"
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    y = None

    # Production labels may not always be available.
    if target in df.columns:

        y = pd.to_numeric(
            df[target],
            errors="raise"
        )

        if not y.isin([0, 1]).all():

            raise ValueError(
                "Target must contain only 0 and 1."
            )

        y = y.astype(int)

    print(f"Samples: {len(X)}")

    print(
        f"Missing feature values: "
        f"{X.isna().sum().sum()}"
    )

    print(
        f"Actual labels available: "
        f"{y is not None}"
    )

    return X, y



# 6. GENERATE MODEL PREDICTIONS


def generate_predictions(model, X, threshold):

    classes = np.asarray(model.classes_)

    positive_indices = np.where(
        classes == 1
    )[0]

    if len(positive_indices) != 1:

        raise ValueError(
            "Positive class 1 not found."
        )

    positive_index = positive_indices[0]

    probabilities = model.predict_proba(X)[
        :, positive_index
    ]

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Invalid prediction probabilities."
        )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return probabilities, predictions



# 7. CALCULATE PERFORMANCE METRICS


def calculate_metrics(
    y_true,
    probabilities,
    predictions
):

    if y_true is None:
        return None

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    has_both_classes = (
        len(np.unique(y_true)) == 2
    )

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    metrics = {

        "accuracy": float(accuracy),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "auc": float(
            roc_auc_score(
                y_true,
                probabilities
            )
        ) if has_both_classes else None,

        "average_precision": float(
            average_precision_score(
                y_true,
                probabilities
            )
        ) if has_both_classes else None,

        "error_rate": float(
            1 - accuracy
        ),

        "log_loss": float(
            log_loss(
                y_true,
                probabilities,
                labels=[0, 1]
            )
        ),

        "brier_score": float(
            brier_score_loss(
                y_true,
                probabilities
            )
        ),

        "actual_default_rate": float(
            np.mean(y_true)
        ),

        "predicted_default_rate": float(
            np.mean(predictions)
        ),

        "true_negative": int(tn),

        "false_positive": int(fp),

        "false_negative": int(fn),

        "true_positive": int(tp),

        "confusion_matrix": matrix.tolist()
    }

    return metrics



# 8. PREDICTION STATISTICS


def prediction_statistics(
    probabilities,
    predictions
):

    return {

        "total_predictions": int(
            len(predictions)
        ),

        "predicted_non_defaults": int(
            np.sum(predictions == 0)
        ),

        "predicted_defaults": int(
            np.sum(predictions == 1)
        ),

        "predicted_default_rate": float(
            np.mean(predictions)
        ),

        "mean_probability": float(
            np.mean(probabilities)
        ),

        "median_probability": float(
            np.median(probabilities)
        ),

        "std_probability": float(
            np.std(probabilities)
        ),

        "min_probability": float(
            np.min(probabilities)
        ),

        "max_probability": float(
            np.max(probabilities)
        )
    }

# 9. EVALUATE DATASET


def evaluate_dataset(
    model,
    df,
    metadata,
    dataset_name
):

    print("\n" + "=" * 65)

    print(f"EVALUATING: {dataset_name}")

    print("=" * 65)

    X, y = prepare_dataset(
        df,
        metadata
    )

    probabilities, predictions = (
        generate_predictions(
            model,
            X,
            metadata["threshold"]
        )
    )

    metrics = calculate_metrics(
        y,
        probabilities,
        predictions
    )

    statistics = prediction_statistics(
        probabilities,
        predictions
    )

    if metrics is not None:

        print("\nMODEL PERFORMANCE")

        for key, value in metrics.items():

            if isinstance(value, float):

                print(
                    f"{key:25s}: {value:.4f}"
                )

        print("\nClassification report:")

        print(
            classification_report(
                y,
                predictions,
                labels=[0, 1],
                zero_division=0
            )
        )

        print("\nConfusion matrix:")

        print(
            np.array(
                metrics["confusion_matrix"]
            )
        )

    else:

        print(
            "Actual labels unavailable. "
            "Performance evaluation skipped."
        )

    return {

        "dataset": dataset_name,

        "records": len(X),

        "metrics": metrics,

        "prediction_statistics": statistics,

        "probabilities": probabilities,

        "predictions": predictions,

        "actual_labels": y
    }



# 10. PREDICTION DRIFT DETECTION

def detect_prediction_drift(
    baseline,
    current,
    comparison_name
):

    ref_probs = baseline["probabilities"]

    prod_probs = current["probabilities"]

    ref_preds = baseline["predictions"]

    prod_preds = current["predictions"]

    # Probability distribution drift.

    ref_counts, prod_counts = (
        numerical_distributions(
            ref_probs,
            prod_probs
        )
    )

    probability_psi = calculate_psi(
        ref_counts,
        prod_counts
    )

    probability_jsd = calculate_jsd(
        ref_counts,
        prod_counts
    )

    probability_severity = (
        classify_overall_severity(
            probability_psi,
            probability_jsd
        )
    )

    # Predicted class distribution drift.

    ref_class_counts = np.bincount(
        ref_preds,
        minlength=2
    )

    prod_class_counts = np.bincount(
        prod_preds,
        minlength=2
    )

    prediction_psi = calculate_psi(
        ref_class_counts,
        prod_class_counts
    )

    prediction_jsd = calculate_jsd(
        ref_class_counts,
        prod_class_counts
    )

    prediction_severity = (
        classify_overall_severity(
            prediction_psi,
            prediction_jsd
        )
    )

    baseline_rate = float(
        np.mean(ref_preds)
    )

    current_rate = float(
        np.mean(prod_preds)
    )

    overall_severity = max(
        probability_severity,
        prediction_severity,
        key=lambda value: SEVERITY_LEVELS[value]
    )

    return {

        "comparison": comparison_name,

        "probability_psi": probability_psi,

        "probability_jsd": probability_jsd,

        "probability_severity":
            probability_severity,

        "prediction_psi": prediction_psi,

        "prediction_jsd": prediction_jsd,

        "prediction_severity":
            prediction_severity,

        "baseline_default_rate":
            baseline_rate,

        "current_default_rate":
            current_rate,

        "default_rate_change":
            current_rate - baseline_rate,

        "mean_probability_change": float(
            np.mean(prod_probs)
            - np.mean(ref_probs)
        ),

        "severity": overall_severity
    }


# 11. PERFORMANCE DEGRADATION SEVERITY


def classify_degradation(degradation):

    if degradation >= CRITICAL_DROP:

        return "CRITICAL"

    if degradation >= WARNING_DROP:

        return "WARNING"

    return "NORMAL"



# 12. COMPARE MODEL PERFORMANCE


def compare_performance(
    baseline_metrics,
    current_metrics,
    comparison_name
):

    if (
        baseline_metrics is None
        or current_metrics is None
    ):
        return []

    results = []

    for metric in (
        HIGHER_IS_BETTER + LOWER_IS_BETTER
    ):

        baseline_value = baseline_metrics.get(
            metric
        )

        current_value = current_metrics.get(
            metric
        )

        if (
            baseline_value is None
            or current_value is None
        ):
            continue

        change = (
            current_value - baseline_value
        )

        if metric in HIGHER_IS_BETTER:

            degradation = (
                baseline_value - current_value
            )

        else:

            degradation = (
                current_value - baseline_value
            )

        relative_change = None

        if abs(baseline_value) > 1e-10:

            relative_change = float(
                change / abs(baseline_value) * 100
            )

        results.append({

            "comparison": comparison_name,

            "metric": metric,

            "baseline_value":
                float(baseline_value),

            "current_value":
                float(current_value),

            "absolute_change":
                float(change),

            "relative_change_percentage":
                relative_change,

            "degradation":
                float(degradation),

            "severity":
                classify_degradation(degradation)
        })

    return results



# 13. PAIRED PREDICTION ANALYSIS


def compare_paired_predictions(
    original_df,
    production_df,
    original_result,
    production_result,
    metadata
):

    # Original and drifted datasets were generated
    # from the same production records.

    if len(original_df) != len(production_df):

        raise ValueError(
            "Paired datasets have different lengths."
        )

    unchanged_features = [

        feature

        for feature in metadata["features"]

        if feature not in [
            "age",
            "limit_bal",
            "bill_amt1",
            "pay_amt1"
        ]
    ]

    pd.testing.assert_frame_equal(
        original_df[unchanged_features]
        .reset_index(drop=True),

        production_df[unchanged_features]
        .reset_index(drop=True),

        check_dtype=False
    )

    target = metadata["target_column"]

    if (
        target in original_df.columns
        and target in production_df.columns
    ):

        if not np.array_equal(
            original_df[target].to_numpy(),
            production_df[target].to_numpy()
        ):

            raise ValueError(
                "Paired target labels do not match."
            )

    original_predictions = (
        original_result["predictions"]
    )

    production_predictions = (
        production_result["predictions"]
    )

    original_probabilities = (
        original_result["probabilities"]
    )

    production_probabilities = (
        production_result["probabilities"]
    )

    changed = (
        original_predictions
        != production_predictions
    )

    probability_change = (
        production_probabilities
        - original_probabilities
    )

    return {

        "total_records": len(changed),

        "changed_predictions": int(
            changed.sum()
        ),

        "unchanged_predictions": int(
            (~changed).sum()
        ),

        "prediction_change_rate": float(
            changed.mean()
        ),

        "non_default_to_default": int(
            np.sum(
                (original_predictions == 0)
                & (production_predictions == 1)
            )
        ),

        "default_to_non_default": int(
            np.sum(
                (original_predictions == 1)
                & (production_predictions == 0)
            )
        ),

        "mean_probability_change": float(
            probability_change.mean()
        ),

        "mean_absolute_probability_change": float(
            np.abs(probability_change).mean()
        )
    }


# 14. SAVE PREDICTION RESULTS


def save_predictions(result):

    output = pd.DataFrame({

        "row_number": np.arange(
            result["records"]
        ),

        "default_probability":
            result["probabilities"],

        "prediction":
            result["predictions"]
    })

    if result["actual_labels"] is not None:

        output["actual_label"] = (
            result["actual_labels"].to_numpy()
        )

        output["correct_prediction"] = (

            output["prediction"]
            == output["actual_label"]
        )

    output_file = REPORT_DIR / (
        f"{result['dataset']}_predictions.csv"
    )

    output.to_csv(
        output_file,
        index=False
    )

    print(f"Predictions saved: {output_file}")

# 15. PERFORMANCE COMPARISON PLOT


def plot_performance(
    validation_metrics,
    original_metrics,
    production_metrics
):

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "auc"
    ]

    datasets = {

        "Validation": validation_metrics,

        "Original Production": original_metrics,

        "Drifted Production": production_metrics
    }

    comparison = pd.DataFrame(
        datasets
    ).reindex(metrics)

    ax = comparison.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.75
    )

    ax.set_title(
        "Model Performance Before and After Drift"
    )

    ax.set_ylabel("Metric Score")

    ax.set_ylim(0, 1.05)

    ax.grid(
        axis="y",
        alpha=0.25
    )

    plt.xticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "performance_comparison.png",
        dpi=150
    )

    plt.close()



# 16. PROBABILITY DISTRIBUTION PLOT


def plot_probability_distribution(
    original_result,
    production_result,
    threshold
):

    plt.figure(figsize=(10, 6))

    bins = np.linspace(
        0, 1, 31
    )

    plt.hist(
        original_result["probabilities"],
        bins=bins,
        density=True,
        alpha=0.55,
        label="Original Production"
    )

    plt.hist(
        production_result["probabilities"],
        bins=bins,
        density=True,
        alpha=0.55,
        label="Drifted Production"
    )

    plt.axvline(
        threshold,
        linestyle="--",
        label=f"Threshold: {threshold:.2f}"
    )

    plt.title(
        "Prediction Probability Drift"
    )

    plt.xlabel(
        "Predicted Default Probability"
    )

    plt.ylabel("Density")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "prediction_probability_drift.png",
        dpi=150
    )

    plt.close()



# 17. CONFUSION MATRIX PLOT


def plot_confusion_matrix(
    metrics,
    dataset_name
):

    if metrics is None:
        return

    matrix = np.array(
        metrics["confusion_matrix"]
    )

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    fig.colorbar(image)

    for i in range(2):

        for j in range(2):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > matrix.max() / 2
                    else "black"
                )
            )

    ax.set_xticks([0, 1])

    ax.set_yticks([0, 1])

    ax.set_xticklabels([
        "Non-default",
        "Default"
    ])

    ax.set_yticklabels([
        "Non-default",
        "Default"
    ])

    ax.set_xlabel("Predicted Label")

    ax.set_ylabel("Actual Label")

    ax.set_title(
        f"Confusion Matrix: {dataset_name}"
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / (
            f"{dataset_name}_confusion_matrix.png"
        ),
        dpi=150
    )

    plt.close()



# 18. SAVE MONITORING REPORTS

def save_json(data, filename):

    with open(
        REPORT_DIR / filename,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )


def save_monitoring_reports(
    summary,
    comparison_results,
    prediction_drift_results
):

    save_json(
        summary,
        "model_monitoring_summary.json"
    )

    save_json(
        comparison_results,
        "performance_degradation.json"
    )

    save_json(
        prediction_drift_results,
        "prediction_drift_report.json"
    )

    pd.DataFrame(
        comparison_results
    ).to_csv(
        REPORT_DIR / "performance_degradation.csv",
        index=False
    )

    pd.DataFrame(
        prediction_drift_results
    ).to_csv(
        REPORT_DIR / "prediction_drift_report.csv",
        index=False
    )

    performance_rows = []

    for name, metrics in (
        summary["performance_metrics"].items()
    ):

        if metrics is None:
            continue

        row = {
            "dataset": name
        }

        for key, value in metrics.items():

            if not isinstance(value, list):

                row[key] = value

        performance_rows.append(row)

    pd.DataFrame(
        performance_rows
    ).to_csv(
        REPORT_DIR / "model_performance_report.csv",
        index=False
    )

    save_json(
        summary["performance_metrics"],
        "model_performance_report.json"
    )

    print("\nMonitoring reports saved successfully.")



# 19. MLFLOW MONITORING


def log_monitoring_to_mlflow(summary):

    if not ENABLE_MLFLOW:
        return

    tracking_uri = (
        f"sqlite:///{MLFLOW_DB.as_posix()}"
    )

    mlflow.set_tracking_uri(
        tracking_uri
    )

    mlflow.set_experiment(
        EXPERIMENT_NAME
    )

    with mlflow.start_run(
        run_name="Production Model Monitoring"
    ):

        mlflow.set_tag(
            "run_type",
            "model_monitoring"
        )

        mlflow.log_params({

            "selected_model":
                summary["selected_model"],

            "threshold":
                summary["threshold"],

            "warning_drop":
                WARNING_DROP,

            "critical_drop":
                CRITICAL_DROP
        })

        for dataset_name, metrics in (
            summary["performance_metrics"].items()
        ):

            if metrics is None:
                continue

            for key, value in metrics.items():

                if isinstance(value, (int, float)):

                    mlflow.log_metric(
                        f"{dataset_name}_{key}",
                        value
                    )

        for drift in summary["prediction_drift"]:

            prefix = drift["comparison"]

            for key in [
                "probability_psi",
                "probability_jsd",
                "prediction_psi",
                "prediction_jsd",
                "default_rate_change"
            ]:

                mlflow.log_metric(
                    f"{prefix}_{key}",
                    drift[key]
                )

        mlflow.set_tag(
            "overall_status",
            summary["overall_status"]
        )

        # Log aggregate reports, not individual
        # customer-level predictions.

        report_files = [

            "model_monitoring_summary.json",

            "model_performance_report.csv",

            "performance_degradation.csv",

            "prediction_drift_report.csv"
        ]

        for filename in report_files:

            mlflow.log_artifact(
                str(REPORT_DIR / filename),
                artifact_path="monitoring_reports"
            )

        mlflow.log_artifacts(
            str(PLOT_DIR),
            artifact_path="monitoring_plots"
        )

    print("MLflow monitoring run completed.")



# 20. MAIN FUNCTION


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

    print("ML MODEL MONITORING ENGINE")

    print("=" * 65)

   
    # LOAD MODEL
 
    print("\n[1] Loading trained model...")

    model, metadata = (
        load_model_and_metadata()
    )


    # LOAD DATASETS
   

    print("\n[2] Loading datasets...")

    reference_df = load_dataset(
        REFERENCE_FILE
    )

    original_df = load_dataset(
        ORIGINAL_FILE
    )

    production_df = load_dataset(
        PRODUCTION_FILE
    )

    
    # REFERENCE PREDICTIONS
    

    print("\n[3] Generating reference predictions...")

    # Reference data contains training records.
    # Use its predictions for distribution monitoring,
    # not independent performance evaluation.

    X_reference, _ = prepare_dataset(
        reference_df,
        metadata
    )

    ref_probabilities, ref_predictions = (
        generate_predictions(
            model,
            X_reference,
            metadata["threshold"]
        )
    )

    reference_result = {

        "probabilities": ref_probabilities,

        "predictions": ref_predictions
    }

    
    # ORIGINAL PRODUCTION EVALUATION
    
    print("\n[4] Evaluating original production...")

    original_result = evaluate_dataset(
        model,
        original_df,
        metadata,
        "original_production"
    )

    
    # DRIFTED PRODUCTION EVALUATION
   

    print("\n[5] Evaluating drifted production...")

    production_result = evaluate_dataset(
        model,
        production_df,
        metadata,
        "drifted_production"
    )


    # LOAD VALIDATION BASELINE


    validation_metrics = dict(
        metadata["selected_model_metrics"]
    )

    validation_metrics["error_rate"] = (
        1 - validation_metrics["accuracy"]
    )


    # PERFORMANCE COMPARISON


    print("\n[6] Comparing model performance...")

    comparison_results = []

    comparison_results.extend(
        compare_performance(
            validation_metrics,
            original_result["metrics"],
            "validation_vs_original"
        )
    )

    comparison_results.extend(
        compare_performance(
            validation_metrics,
            production_result["metrics"],
            "validation_vs_drifted"
        )
    )

    comparison_results.extend(
        compare_performance(
            original_result["metrics"],
            production_result["metrics"],
            "original_vs_drifted"
        )
    )

    if comparison_results:

        comparison_df = pd.DataFrame(
            comparison_results
        )

        print(
            comparison_df[[
                "comparison",
                "metric",
                "baseline_value",
                "current_value",
                "degradation",
                "severity"
            ]].to_string(index=False)
        )

    
    # PREDICTION DRIFT
    

    print("\n[7] Detecting prediction drift...")

    prediction_drift_results = [

        detect_prediction_drift(
            reference_result,
            original_result,
            "reference_vs_original"
        ),

        detect_prediction_drift(
            reference_result,
            production_result,
            "reference_vs_drifted"
        ),

        detect_prediction_drift(
            original_result,
            production_result,
            "original_vs_drifted"
        )
    ]

    print(
        pd.DataFrame(
            prediction_drift_results
        )[[
            "comparison",
            "probability_psi",
            "probability_jsd",
            "prediction_psi",
            "prediction_jsd",
            "severity"
        ]].to_string(index=False)
    )

   
    # PAIRED PREDICTION ANALYSIS
    

    print("\n[8] Analyzing prediction changes...")

    paired_analysis = (
        compare_paired_predictions(
            original_df,
            production_df,
            original_result,
            production_result,
            metadata
        )
    )

    for key, value in paired_analysis.items():

        print(f"{key}: {value}")

    
    # OVERALL MONITORING SEVERITY
   

    performance_statuses = [

        result["severity"]

        for result in comparison_results

        if result["comparison"] in [
            "original_vs_drifted",
            "validation_vs_drifted"
        ]
    ]

    prediction_statuses = [

        result["severity"]

        for result in prediction_drift_results

        if result["comparison"] in [
            "reference_vs_drifted",
            "original_vs_drifted"
        ]
    ]

    overall_status = max(

        ["NORMAL"]
        + performance_statuses
        + prediction_statuses,

        key=lambda value:
            SEVERITY_LEVELS[value]
    )

    
    # BUILD SUMMARY
   

    summary = {

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "selected_model":
            metadata["selected_model"],

        "threshold":
            metadata["threshold"],

        "reference_records":
            len(reference_df),

        "production_records":
            len(production_df),

        "performance_metrics": {

            "validation":
                validation_metrics,

            "original_production":
                original_result["metrics"],

            "drifted_production":
                production_result["metrics"]
        },

        "prediction_statistics": {

            "original_production":
                original_result[
                    "prediction_statistics"
                ],

            "drifted_production":
                production_result[
                    "prediction_statistics"
                ]
        },

        "performance_degradation":
            comparison_results,

        "prediction_drift":
            prediction_drift_results,

        "paired_prediction_analysis":
            paired_analysis,

        "thresholds": {

            "warning_drop":
                WARNING_DROP,

            "critical_drop":
                CRITICAL_DROP
        },

        "performance_labels_available": {

            "original_production":
                original_result["metrics"] is not None,

            "drifted_production":
                production_result["metrics"] is not None
        },

        "overall_status":
            overall_status
    }

  
    # SAVE PREDICTIONS


    print("\n[9] Saving predictions...")

    save_predictions(original_result)

    save_predictions(production_result)

   
    # GENERATE PLOTS
   

    print("\n[10] Generating monitoring plots...")

    plot_performance(
        validation_metrics,
        original_result["metrics"],
        production_result["metrics"]
    )

    plot_probability_distribution(
        original_result,
        production_result,
        metadata["threshold"]
    )

    plot_confusion_matrix(
        original_result["metrics"],
        "original_production"
    )

    plot_confusion_matrix(
        production_result["metrics"],
        "drifted_production"
    )

    
    # SAVE REPORTS
   
    print("\n[11] Saving monitoring reports...")

    summary["execution_time_seconds"] = round(
        time.perf_counter() - start_time,
        2
    )

    save_monitoring_reports(
        summary,
        comparison_results,
        prediction_drift_results
    )

    
    # MLFLOW LOGGING
    

    print("\n[12] Logging monitoring results...")

    try:

        log_monitoring_to_mlflow(summary)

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
            "Local monitoring reports remain available."
        )

  
    # FINAL SUMMARY
    

    elapsed_time = (
        time.perf_counter() - start_time
    )

    summary["execution_time_seconds"] = round(
        elapsed_time,
        2
    )

    save_json(
        summary,
        "model_monitoring_summary.json"
    )

    print("\n" + "=" * 65)

    print("PHASE 6 COMPLETE")

    print("=" * 65)

    print(
        f"Selected model: "
        f"{metadata['selected_model']}"
    )

    print(
        f"Prediction threshold: "
        f"{metadata['threshold']}"
    )

    print(
        f"Validation accuracy: "
        f"{validation_metrics['accuracy']:.4f}"
    )

    if original_result["metrics"] is not None:

        print(
            f"Original production accuracy: "
            f"{original_result['metrics']['accuracy']:.4f}"
        )

    if production_result["metrics"] is not None:

        print(
            f"Drifted production accuracy: "
            f"{production_result['metrics']['accuracy']:.4f}"
        )

    print(
        f"Changed predictions: "
        f"{paired_analysis['changed_predictions']}"
    )

    print(
        f"Prediction change rate: "
        f"{paired_analysis['prediction_change_rate'] * 100:.2f}%"
    )

    print(
        f"Overall monitoring status: "
        f"{overall_status}"
    )

    print(
        f"MLflow logging: "
        f"{summary['mlflow_logging_status']}"
    )

    print(
        f"Execution time: "
        f"{elapsed_time:.2f} seconds"
    )

    print(
        f"Reports directory: {REPORT_DIR}"
    )

    print(
        "\nModel monitoring completed successfully."
    )


if __name__ == "__main__":

    main()
