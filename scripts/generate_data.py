
import os
import pandas as pd
from sklearn.model_selection import train_test_split


# ==============================
# 1. PATH CONFIGURATION
# ==============================

INPUT_FILE = "data/cleaned.csv"

REFERENCE_FILE = "data/reference.csv"
PRODUCTION_FILE = "data/production.csv"

# Production data before introducing drift
ORIGINAL_PRODUCTION_FILE = "data/production_original.csv"


# ==============================
# 2. SETTINGS
# ==============================

RANDOM_STATE = 42
REFERENCE_SIZE = 0.80

TARGET_COLUMN = "default_payment_next_month"


# ==============================
# 3. LOAD CLEANED DATASET
# ==============================

print("\n[1] Loading cleaned dataset...")

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print(f"Cleaned dataset shape: {df.shape}")

if TARGET_COLUMN not in df.columns:
    raise ValueError(
        f"Target column '{TARGET_COLUMN}' not found."
    )

if not df[TARGET_COLUMN].isin([0, 1]).all():
    raise ValueError(
        "Target column must contain only 0 and 1."
    )

print(f"Target column: {TARGET_COLUMN}")

print("\nTarget distribution:")

print(
    df[TARGET_COLUMN]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ==============================
# 4. STRATIFIED DATA SPLIT
# ==============================

print("\n[2] Splitting dataset...")

reference_df, production_df = train_test_split(
    df,
    train_size=REFERENCE_SIZE,
    random_state=RANDOM_STATE,
    stratify=df[TARGET_COLUMN]
)

reference_df = reference_df.reset_index(drop=True)

production_df = production_df.reset_index(drop=True)

# Preserve original production data
original_production_df = production_df.copy(deep=True)

print(f"Reference dataset:  {reference_df.shape}")
print(f"Production dataset: {production_df.shape}")


# ==============================
# 5. CONTROLLED DRIFT CONFIG
# ==============================

print("\n[3] Configuring controlled drift...")

DRIFT_CONFIG = {
    "age": {
        "type": "shift",
        "value": 5
    },

    "limit_bal": {
        "type": "multiply",
        "value": 1.25
    },

    "bill_amt1": {
        "type": "multiply",
        "value": 1.20
    },

    "pay_amt1": {
        "type": "multiply",
        "value": 1.30
    }
}


# Validate drift features

for feature in DRIFT_CONFIG:

    if feature not in production_df.columns:
        raise ValueError(
            f"Drift feature '{feature}' not found."
        )

    if feature == TARGET_COLUMN:
        raise ValueError(
            "Drift cannot be applied to target column."
        )

    print(f"Drift will be introduced into: {feature}")


# ==============================
# 6. STATISTICS BEFORE DRIFT
# ==============================

print("\n[4] Statistics BEFORE drift")

for feature in DRIFT_CONFIG:

    reference_mean = reference_df[feature].mean()

    production_mean = production_df[feature].mean()

    print(
        f"{feature:15s} | "
        f"Reference: {reference_mean:12.2f} | "
        f"Production: {production_mean:12.2f}"
    )


# ==============================
# 7. INTRODUCE CONTROLLED DRIFT
# ==============================

print("\n[5] Introducing controlled drift...")

for feature, config in DRIFT_CONFIG.items():

    drift_type = config["type"]
    drift_value = config["value"]

    if drift_type == "shift":

        production_df[feature] = (
            production_df[feature] + drift_value
        )

    elif drift_type == "multiply":

        production_df[feature] = (
            production_df[feature] * drift_value
        )

    else:
        raise ValueError(
            f"Unsupported drift type: {drift_type}"
        )

    print(
        f"{feature}: {drift_type} by {drift_value}"
    )


# ==============================
# 8. MAINTAIN REALISTIC VALUES
# ==============================

print("\n[6] Validating feature values...")

# Age should remain realistic

production_df["age"] = (
    production_df["age"]
    .clip(lower=18, upper=80)
)

# Credit limit must remain positive

production_df["limit_bal"] = (
    production_df["limit_bal"]
    .clip(lower=1)
)

# Only the modified payment column is clipped

production_df["pay_amt1"] = (
    production_df["pay_amt1"]
    .clip(lower=0)
)

# IMPORTANT:
# Do not clip negative bill amounts.
# Negative bills may represent overpayments
# or credit balances.


# ==============================
# 9. PROTECT TARGET COLUMN
# ==============================

print("\n[7] Verifying target integrity...")

pd.testing.assert_series_equal(
    production_df[TARGET_COLUMN],
    original_production_df[TARGET_COLUMN]
)

print("Target column successfully preserved.")

print("\nReference target distribution:")

print(reference_df[TARGET_COLUMN].value_counts())

print("\nProduction target distribution:")

print(production_df[TARGET_COLUMN].value_counts())


# Verify non-drift features remain unchanged

unchanged_columns = [
    column
    for column in production_df.columns
    if column not in DRIFT_CONFIG
]

pd.testing.assert_frame_equal(
    production_df[unchanged_columns],
    original_production_df[unchanged_columns]
)

print("Non-drift features successfully preserved.")


# ==============================
# 10. STATISTICS AFTER DRIFT
# ==============================

print("\n[8] Statistics AFTER drift")

drift_summary = []

for feature in DRIFT_CONFIG:

    reference_mean = reference_df[feature].mean()

    original_mean = (
        original_production_df[feature].mean()
    )

    drifted_mean = production_df[feature].mean()

    percentage_change = (
        ((drifted_mean - original_mean)
         / abs(original_mean)) * 100
        if original_mean != 0
        else float("nan")
    )

    drift_summary.append({
        "Feature": feature,
        "Reference Mean": reference_mean,
        "Original Mean": original_mean,
        "Drifted Mean": drifted_mean,
        "Change (%)": percentage_change
    })

drift_summary_df = pd.DataFrame(drift_summary)

print(
    drift_summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)


# ==============================
# 11. SAVE DATASETS
# ==============================

print("\n[9] Saving datasets...")

os.makedirs("data", exist_ok=True)

reference_df.to_csv(
    REFERENCE_FILE,
    index=False
)

production_df.to_csv(
    PRODUCTION_FILE,
    index=False
)

original_production_df.to_csv(
    ORIGINAL_PRODUCTION_FILE,
    index=False
)

drift_summary_df.to_csv(
    "data/drift_summary.csv",
    index=False
)

print(f"Reference saved: {REFERENCE_FILE}")

print(f"Production saved: {PRODUCTION_FILE}")

print(
    f"Original production saved: "
    f"{ORIGINAL_PRODUCTION_FILE}"
)

print("Drift summary saved: data/drift_summary.csv")


# ==============================
# 12. FINAL SUMMARY
# ==============================

print("\n" + "=" * 60)
print("DATA GENERATION COMPLETE")
print("=" * 60)

print(f"Total records:      {len(df)}")
print(f"Reference records:  {len(reference_df)}")
print(f"Production records: {len(production_df)}")

print(f"Number of features: {df.shape[1] - 1}")

print(f"Drifted features:   {len(DRIFT_CONFIG)}")

print("\nMissing values:")

print(
    f"Reference:  "
    f"{reference_df.isnull().sum().sum()}"
)

print(
    f"Production: "
    f"{production_df.isnull().sum().sum()}"
)

print("\nData generation completed successfully.")
