import os
import json
import time
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.stats import chi2_contingency
from scipy.spatial.distance import jensenshannon
from datetime import datetime, timezone

from feature_engineering import create_features

warnings.filterwarnings("default")

# 1. PATH CONFIGURATION

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_DIR = os.path.join(BASE_DIR, "data")

REPORT_DIR = os.path.join(BASE_DIR, "reports")

PLOT_DIR = os.path.join(REPORT_DIR, "plots")

REFERENCE_FILE = os.path.join(
    DATA_DIR, "reference.csv"
)

PRODUCTION_FILE = os.path.join(
    DATA_DIR, "production.csv"
)

ORIGINAL_PRODUCTION_FILE = os.path.join(
    DATA_DIR, "production_original.csv"
)

TARGET_COLUMN = "default_payment_next_month"

MONITOR_ENGINEERED_FEATURES = True

N_BINS = 10

EPSILON = 1e-6

ALPHA = 0.05

# 2. DRIFT THRESHOLDS

PSI_WARNING = 0.10
PSI_CRITICAL = 0.25

JSD_WARNING = 0.05
JSD_CRITICAL = 0.10

CATEGORICAL_FEATURES = [
    "sex",
    "education",
    "marriage",
    "pay_0",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
    "delay_count",
    "max_delay"
]

EXPECTED_DRIFT_FEATURES = [
    "age",
    "limit_bal",
    "bill_amt1",
    "pay_amt1"
]

# 3. LOAD DATASETS

def load_dataset(file_path):

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if df.empty:

        raise ValueError(
            f"Dataset is empty: {file_path}"
        )

    print(
        f"Loaded {os.path.basename(file_path)}: "
        f"{df.shape}"
    )

    return df

# 4. DATA VALIDATION

def validate_datasets(reference, production):

    reference_features = [
        col for col in reference.columns
        if col != TARGET_COLUMN
    ]

    production_features = [
        col for col in production.columns
        if col != TARGET_COLUMN
    ]

    missing_columns = sorted(
        set(reference_features)
        - set(production_features)
    )

    extra_columns = sorted(
        set(production_features)
        - set(reference_features)
    )

    if missing_columns or extra_columns:

        raise ValueError(
            f"Schema mismatch.\n"
            f"Missing columns: {missing_columns}\n"
            f"Extra columns: {extra_columns}"
        )

    print("Schema validation: PASSED")

    for name, dataset in [
        ("Reference", reference),
        ("Production", production)
    ]:

        if TARGET_COLUMN in dataset.columns:

            if not dataset[TARGET_COLUMN].isin(
                [0, 1]
            ).all():

                raise ValueError(
                    f"Invalid target values in {name}"
                )

        for feature in reference_features:

            converted = pd.to_numeric(
                dataset[feature],
                errors="coerce"
            )

            invalid = (
                dataset[feature].notna()
                & converted.isna()
            )

            if invalid.any():

                raise ValueError(
                    f"Non-numeric values found in "
                    f"{name}: {feature}"
                )

    print(
        f"Reference missing values: "
        f"{reference.isna().sum().sum()}"
    )

    print(
        f"Production missing values: "
        f"{production.isna().sum().sum()}"
    )

    print(
        f"Reference duplicate rows: "
        f"{reference.duplicated().sum()}"
    )

    print(
        f"Production duplicate rows: "
        f"{production.duplicated().sum()}"
    )

    return reference_features

# 5. PREPARE FEATURES

def prepare_features(df):

    features = df.drop(
        columns=[TARGET_COLUMN],
        errors="ignore"
    ).copy()

    features = features.apply(
        pd.to_numeric,
        errors="raise"
    )

    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if MONITOR_ENGINEERED_FEATURES:

        features = create_features(features)

    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return features

# 6. NUMERICAL DISTRIBUTIONS

def numerical_distributions(reference, production):

    ref = pd.Series(reference).dropna().to_numpy()

    prod = pd.Series(production).dropna().to_numpy()

    if len(ref) == 0:

        # Distinguish observed values from missing values.
        ref_counts = np.array(
            [0, len(reference)],
            dtype=float
        )

        prod_counts = np.array(
            [
                len(prod),
                pd.Series(production).isna().sum()
            ],
            dtype=float
        )

        return ref_counts, prod_counts

    quantiles = np.linspace(
        0, 1, N_BINS + 1
    )

    bins = np.unique(
        np.quantile(ref, quantiles)
    )

    if len(bins) < 2:

        # Handle constant reference features.
        value = bins[0]

        ref_counts = np.array([
            np.sum(ref < value),
            np.sum(ref == value),
            np.sum(ref > value)
        ])

        prod_counts = np.array([
            np.sum(prod < value),
            np.sum(prod == value),
            np.sum(prod > value)
        ])

    else:

        # Include production values outside reference range.
        bins[0] = -np.inf
        bins[-1] = np.inf

        ref_counts, _ = np.histogram(
            ref,
            bins=bins
        )

        prod_counts, _ = np.histogram(
            prod,
            bins=bins
        )

    # Include missing values as a separate distribution bin.
    ref_counts = np.append(
        ref_counts,
        pd.Series(reference).isna().sum()
    )

    prod_counts = np.append(
        prod_counts,
        pd.Series(production).isna().sum()
    )

    return (
        ref_counts.astype(float),
        prod_counts.astype(float)
    )

# 7. CATEGORICAL DISTRIBUTIONS

def categorical_distributions(reference, production):

    reference = pd.Series(reference).astype(
        "string"
    ).fillna("__MISSING__")

    production = pd.Series(production).astype(
        "string"
    ).fillna("__MISSING__")

    categories = sorted(
        set(reference.unique())
        | set(production.unique())
    )

    ref_counts = (
        reference.value_counts()
        .reindex(categories, fill_value=0)
        .to_numpy(dtype=float)
    )

    prod_counts = (
        production.value_counts()
        .reindex(categories, fill_value=0)
        .to_numpy(dtype=float)
    )

    return ref_counts, prod_counts, categories

# 8. NORMALIZE DISTRIBUTIONS

def normalize_distribution(counts):

    counts = np.asarray(
        counts,
        dtype=float
    )

    total = counts.sum()

    if total <= 0:

        raise ValueError(
            "Cannot normalize an empty distribution."
        )

    probabilities = counts / total

    probabilities = np.maximum(
        probabilities,
        EPSILON
    )

    probabilities /= probabilities.sum()

    return probabilities

# 9. POPULATION STABILITY INDEX (PSI)

def calculate_psi(reference_counts, production_counts):

    ref = normalize_distribution(
        reference_counts
    )

    prod = normalize_distribution(
        production_counts
    )

    psi = np.sum(
        (prod - ref)
        * np.log(prod / ref)
    )

    return float(psi)

# 10. JENSEN-SHANNON DIVERGENCE (JSD)

def calculate_jsd(reference_counts, production_counts):

    ref = normalize_distribution(
        reference_counts
    )

    prod = normalize_distribution(
        production_counts
    )

    # scipy returns Jensen-Shannon distance.
    # Squaring it gives Jensen-Shannon divergence.

    js_distance = jensenshannon(
        ref,
        prod,
        base=2
    )

    return float(js_distance ** 2)

# 11. CHI-SQUARE TEST

def calculate_chi_square(
    reference_counts,
    production_counts
):

    observed = np.vstack([
        reference_counts,
        production_counts
    ])

    # Remove categories absent from both datasets.
    observed = observed[
        :,
        observed.sum(axis=0) > 0
    ]

    if observed.shape[1] < 2:

        return None, None, False

    if np.any(observed.sum(axis=1) == 0):

        return None, None, False

    chi2, p_value, dof, expected = (
        chi2_contingency(
            observed,
            correction=False
        )
    )

    # Check expected-frequency assumptions.
    reliable = bool(
        np.all(expected >= 1)
        and np.mean(expected < 5) <= 0.20
    )

    return (
        float(chi2),
        float(p_value),
        reliable
    )

# 12. MULTIPLE TESTING CORRECTION

def adjust_p_values(results):

    # Benjamini-Hochberg FDR correction.

    valid = [
        (index, result["chi_square_p_value"])

        for index, result in enumerate(results)

        if result["chi_square_p_value"] is not None
        and result["chi_square_reliable"]
    ]

    for result in results:

        result["adjusted_p_value"] = None
        result["statistically_significant"] = None

    if not valid:

        return results

    valid.sort(key=lambda item: item[1])

    m = len(valid)

    previous = 1.0

    for position in range(m - 1, -1, -1):

        index, p_value = valid[position]

        adjusted = min(
            previous,
            p_value * m / (position + 1),
            1.0
        )

        previous = adjusted

        results[index]["adjusted_p_value"] = (
            float(adjusted)
        )

        results[index]["statistically_significant"] = (
            bool(adjusted < ALPHA)
        )

    return results

# 13. DRIFT SEVERITY CLASSIFICATION

def classify_psi(psi):

    if psi >= PSI_CRITICAL:

        return "CRITICAL"

    elif psi >= PSI_WARNING:

        return "WARNING"

    return "NORMAL"


def classify_jsd(jsd):

    if jsd >= JSD_CRITICAL:

        return "CRITICAL"

    elif jsd >= JSD_WARNING:

        return "WARNING"

    return "NORMAL"


def classify_overall_severity(psi, jsd):

    psi_status = classify_psi(psi)

    jsd_status = classify_jsd(jsd)

    if "CRITICAL" in [psi_status, jsd_status]:

        return "CRITICAL"

    if "WARNING" in [psi_status, jsd_status]:

        return "WARNING"

    return "NORMAL"

# 14. DISTRIBUTION STATISTICS

def calculate_statistics(series):

    series = pd.Series(series)

    valid = series.dropna()

    statistics = {

        "count": int(len(series)),

        "missing_count": int(
            series.isna().sum()
        ),

        "missing_percentage": float(
            series.isna().mean() * 100
        ),

        "mean": None,

        "median": None,

        "std": None,

        "min": None,

        "max": None,

        "q1": None,

        "q3": None
    }

    if len(valid) > 0:

        statistics.update({

            "mean": float(valid.mean()),

            "median": float(valid.median()),

            "std": float(valid.std(ddof=0)),

            "min": float(valid.min()),

            "max": float(valid.max()),

            "q1": float(valid.quantile(0.25)),

            "q3": float(valid.quantile(0.75))
        })

    return statistics

# 15. FEATURE-WISE DRIFT DETECTION

def detect_feature_drift(
    feature,
    reference,
    production
):

    ref = reference[feature]

    prod = production[feature]

    chi2 = None

    p_value = None

    chi_square_reliable = False

    if feature in CATEGORICAL_FEATURES:

        feature_type = "categorical"

        ref_counts, prod_counts, categories = (
            categorical_distributions(
                ref,
                prod
            )
        )

        chi2, p_value, chi_square_reliable = (
            calculate_chi_square(
                ref_counts,
                prod_counts
            )
        )

    else:

        feature_type = "numerical"

        ref_counts, prod_counts = (
            numerical_distributions(
                ref,
                prod
            )
        )

    psi = calculate_psi(
        ref_counts,
        prod_counts
    )

    jsd = calculate_jsd(
        ref_counts,
        prod_counts
    )

    severity = classify_overall_severity(
        psi,
        jsd
    )

    ref_stats = calculate_statistics(ref)

    prod_stats = calculate_statistics(prod)

    mean_change = None

    mean_change_percentage = None

    if (
        feature_type == "numerical"
        and ref_stats["mean"] is not None
        and prod_stats["mean"] is not None
    ):

        mean_change = (
            prod_stats["mean"]
            - ref_stats["mean"]
        )

        if abs(ref_stats["mean"]) > EPSILON:

            mean_change_percentage = (
                mean_change
                / abs(ref_stats["mean"])
                * 100
            )

    return {

        "feature": feature,

        "feature_type": feature_type,

        "psi": psi,

        "jsd": jsd,

        "chi_square": chi2,

        "chi_square_p_value": p_value,

        "chi_square_reliable":
            chi_square_reliable,

        "psi_severity": classify_psi(psi),

        "jsd_severity": classify_jsd(jsd),

        "severity": severity,

        "drift_detected":
            severity != "NORMAL",

        "expected_drift_feature":
            feature in EXPECTED_DRIFT_FEATURES,

        "reference_mean":
            ref_stats["mean"],

        "production_mean":
            prod_stats["mean"],

        "mean_change":
            mean_change,

        "mean_change_percentage":
            mean_change_percentage,

        "reference_missing_percentage":
            ref_stats["missing_percentage"],

        "production_missing_percentage":
            prod_stats["missing_percentage"],

        "reference_statistics":
            ref_stats,

        "production_statistics":
            prod_stats
    }

# 16. RUN DRIFT DETECTION

def run_drift_detection(
    reference,
    production,
    comparison_name
):

    print("\n" + "=" * 85)

    print(f"COMPARISON: {comparison_name}")

    print("=" * 85)

    results = []

    for feature in reference.columns:

        result = detect_feature_drift(
            feature,
            reference,
            production
        )

        results.append(result)

        print(
            f"{feature:25s} | "
            f"PSI: {result['psi']:8.4f} | "
            f"JSD: {result['jsd']:8.4f} | "
            f"{result['severity']}"
        )

    results = adjust_p_values(results)

    return results

# 17. GENERATE DRIFT SUMMARY

def generate_summary(results, comparison_name):

    total_features = len(results)

    normal = sum(
        result["severity"] == "NORMAL"
        for result in results
    )

    warning = sum(
        result["severity"] == "WARNING"
        for result in results
    )

    critical = sum(
        result["severity"] == "CRITICAL"
        for result in results
    )

    drifted = warning + critical

    detected_features = [

        result["feature"]

        for result in results

        if result["drift_detected"]
    ]

    expected_detected = [

        feature

        for feature in EXPECTED_DRIFT_FEATURES

        if feature in detected_features
    ]

    expected_not_detected = [

        feature

        for feature in EXPECTED_DRIFT_FEATURES

        if feature not in detected_features
    ]

    if critical > 0:

        overall_status = "CRITICAL"

    elif warning > 0:

        overall_status = "WARNING"

    else:

        overall_status = "NORMAL"

    summary = {

        "comparison": comparison_name,

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_features": total_features,

        "normal_features": normal,

        "warning_features": warning,

        "critical_features": critical,

        "drifted_features": drifted,

        "drift_percentage": float(
            drifted / total_features * 100
        ),

        "average_psi": float(
            np.mean([
                result["psi"]
                for result in results
            ])
        ),

        "average_jsd": float(
            np.mean([
                result["jsd"]
                for result in results
            ])
        ),

        "overall_status": overall_status,

        "detected_features":
            detected_features,

        "expected_drift_detected":
            expected_detected,

        "expected_drift_not_detected":
            expected_not_detected
    }

    return summary

# 18. SAVE DISTRIBUTION PLOTS

def plot_feature_distribution(
    feature,
    reference,
    production,
    comparison_name
):

    ref = reference[feature].dropna()

    prod = production[feature].dropna()

    if ref.empty or prod.empty:

        return

    plt.figure(figsize=(10, 5))

    if feature in CATEGORICAL_FEATURES:

        ref_counts, prod_counts, categories = (
            categorical_distributions(
                reference[feature],
                production[feature]
            )
        )

        ref_probs = (
            ref_counts / ref_counts.sum()
        )

        prod_probs = (
            prod_counts / prod_counts.sum()
        )

        positions = np.arange(
            len(categories)
        )

        width = 0.35

        plt.bar(
            positions - width / 2,
            ref_probs,
            width,
            label="Reference",
            alpha=0.8
        )

        plt.bar(
            positions + width / 2,
            prod_probs,
            width,
            label="Production",
            alpha=0.8
        )

        plt.xticks(
            positions,
            categories,
            rotation=45
        )

        plt.ylabel("Relative Frequency")

    else:

        combined = np.concatenate([
            ref.to_numpy(),
            prod.to_numpy()
        ])

        bins = np.histogram_bin_edges(
            combined,
            bins=30
        )

        plt.hist(
            ref,
            bins=bins,
            density=True,
            alpha=0.5,
            label="Reference"
        )

        plt.hist(
            prod,
            bins=bins,
            density=True,
            alpha=0.5,
            label="Production"
        )

        plt.ylabel("Density")

    plt.title(
        f"{feature} - Distribution Comparison"
    )

    plt.xlabel(feature)

    plt.legend()

    plt.grid(alpha=0.2)

    plt.tight_layout()

    output_directory = os.path.join(
        PLOT_DIR,
        comparison_name
    )

    os.makedirs(
        output_directory,
        exist_ok=True
    )

    output_file = os.path.join(
        output_directory,
        f"{feature}_distribution.png"
    )

    plt.savefig(
        output_file,
        dpi=150
    )

    plt.close()

# 19. GENERATE PSI OVERVIEW PLOT

def plot_psi_overview(results, comparison_name):

    df = pd.DataFrame(results)

    df = df.sort_values(
        "psi",
        ascending=True
    )

    colors = df["severity"].map({

        "NORMAL": "seagreen",

        "WARNING": "orange",

        "CRITICAL": "crimson"
    })

    plt.figure(
        figsize=(12, max(8, len(df) * 0.35))
    )

    plt.barh(
        df["feature"],
        df["psi"],
        color=colors
    )

    plt.axvline(
        PSI_WARNING,
        color="orange",
        linestyle="--",
        label="Warning threshold"
    )

    plt.axvline(
        PSI_CRITICAL,
        color="red",
        linestyle="--",
        label="Critical threshold"
    )

    plt.xlabel("Population Stability Index")

    plt.title(
        f"Feature Drift Overview: {comparison_name}"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            f"{comparison_name}_psi_overview.png"
        ),
        dpi=150
    )

    plt.close()

# 20. SAVE REPORTS

def save_reports(results, summary, comparison_name):

    df = pd.DataFrame(results)

    df = df.sort_values(
        "psi",
        ascending=False
    )

    csv_df = df.drop(
        columns=[
            "reference_statistics",
            "production_statistics"
        ],
        errors="ignore"
    )

    csv_file = os.path.join(
        REPORT_DIR,
        f"{comparison_name}_drift_report.csv"
    )

    csv_df.to_csv(
        csv_file,
        index=False
    )

    json_file = os.path.join(
        REPORT_DIR,
        f"{comparison_name}_drift_report.json"
    )

    with open(
        json_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False
        )

    summary_file = os.path.join(
        REPORT_DIR,
        f"{comparison_name}_drift_summary.json"
    )

    with open(
        summary_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    print(f"\nCSV report: {csv_file}")

    print(f"JSON report: {json_file}")

    print(f"Summary: {summary_file}")

# 21. DISPLAY SUMMARY

def print_summary(summary):

    print("\n" + "=" * 60)

    print("DRIFT DETECTION SUMMARY")

    print("=" * 60)

    print(
        f"Comparison: "
        f"{summary['comparison']}"
    )

    print(
        f"Total features: "
        f"{summary['total_features']}"
    )

    print(
        f"Normal features: "
        f"{summary['normal_features']}"
    )

    print(
        f"Warning features: "
        f"{summary['warning_features']}"
    )

    print(
        f"Critical features: "
        f"{summary['critical_features']}"
    )

    print(
        f"Drifted features: "
        f"{summary['drifted_features']}"
    )

    print(
        f"Drift percentage: "
        f"{summary['drift_percentage']:.2f}%"
    )

    print(
        f"Average PSI: "
        f"{summary['average_psi']:.4f}"
    )

    print(
        f"Average JSD: "
        f"{summary['average_jsd']:.4f}"
    )

    print(
        f"Overall status: "
        f"{summary['overall_status']}"
    )

    print("\nDetected drift features:")

    for feature in summary["detected_features"]:

        print(f"  - {feature}")

    print("\nExpected drift features detected:")

    for feature in summary["expected_drift_detected"]:

        print(f"  - {feature}")

    print("\nExpected drift features not detected:")

    for feature in summary["expected_drift_not_detected"]:

        print(f"  - {feature}")

# 22. MAIN FUNCTION

def main():

    start_time = time.perf_counter()

    os.makedirs(
        REPORT_DIR,
        exist_ok=True
    )

    os.makedirs(
        PLOT_DIR,
        exist_ok=True
    )

    print("=" * 60)

    print("ML DATA DRIFT DETECTION ENGINE")

    print("=" * 60)

    # LOAD DATASETS
    print("\n[1] Loading datasets...")

    reference_df = load_dataset(
        REFERENCE_FILE
    )

    production_df = load_dataset(
        PRODUCTION_FILE
    )

    original_df = load_dataset(
        ORIGINAL_PRODUCTION_FILE
    )

    # VALIDATE DATASETS
    print("\n[2] Validating datasets...")

    raw_features = validate_datasets(
        reference_df,
        production_df
    )

    validate_datasets(
        reference_df,
        original_df
    )
    # FEATURE ENGINEERING
    print("\n[3] Preparing features...")

    reference = prepare_features(
        reference_df
    )

    production = prepare_features(
        production_df
    )

    original = prepare_features(
        original_df
    )

    production = production[
        reference.columns
    ]

    original = original[
        reference.columns
    ]

    print(
        f"Original features: {len(raw_features)}"
    )

    print(
        f"Total monitored features: "
        f"{reference.shape[1]}"
    )
    # DATASET COMPARISONS
    comparisons = [

        (
            "baseline",
            reference,
            original
        ),

        (
            "production",
            reference,
            production
        ),

        (
            "controlled_drift",
            original,
            production
        )
    ]

    all_summaries = {}

    for comparison_name, ref, prod in comparisons:

        print(
            f"\n[4] Detecting drift: "
            f"{comparison_name}"
        )

        results = run_drift_detection(
            ref,
            prod,
            comparison_name
        )
        # GENERATE SUMMARY
        summary = generate_summary(
            results,
            comparison_name
        )

        all_summaries[comparison_name] = summary

        print_summary(summary)

        # SAVE REPORTS
  
        print("\n[5] Saving drift reports...")

        save_reports(
            results,
            summary,
            comparison_name
        )

        # GENERATE PLOTS

        print("\n[6] Generating distribution plots...")

        for result in results:

            feature = result["feature"]

            if (
                result["drift_detected"]
                or feature in EXPECTED_DRIFT_FEATURES
            ):

                plot_feature_distribution(
                    feature,
                    ref,
                    prod,
                    comparison_name
                )

        plot_psi_overview(
            results,
            comparison_name
        )

    # FINAL COMBINED SUMMARY

    elapsed_time = (
        time.perf_counter() - start_time
    )

    final_summary = {

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "reference_records": len(reference),

        "production_records": len(production),

        "raw_features": len(raw_features),

        "monitored_features": reference.shape[1],

        "thresholds": {

            "psi_warning": PSI_WARNING,

            "psi_critical": PSI_CRITICAL,

            "jsd_warning": JSD_WARNING,

            "jsd_critical": JSD_CRITICAL,

            "chi_square_alpha": ALPHA
        },

        "comparisons": all_summaries,

        "execution_time_seconds":
            round(elapsed_time, 2)
    }

    final_summary_file = os.path.join(
        REPORT_DIR,
        "drift_summary.json"
    )

    with open(
        final_summary_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_summary,
            file,
            indent=4,
            allow_nan=False
        )

    # FINAL OUTPUT

    print("\n" + "=" * 60)

    print("PHASE 5 COMPLETE")

    print("=" * 60)

    print(
        f"Baseline status: "
        f"{all_summaries['baseline']['overall_status']}"
    )

    print(
        f"Production status: "
        f"{all_summaries['production']['overall_status']}"
    )

    print(
        f"Controlled drift status: "
        f"{all_summaries['controlled_drift']['overall_status']}"
    )

    print(
        f"\nExecution time: "
        f"{elapsed_time:.2f} seconds"
    )

    print(f"Reports directory: {REPORT_DIR}")

    print(
        "\nData drift detection completed successfully."
    )


if __name__ == "__main__":

    main()





