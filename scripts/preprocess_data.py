
import os
import pandas as pd
import numpy as np


# ==============================
# 1. PATH CONFIGURATION
# ==============================

RAW_FILE = "data/raw/default of credit card clients.xls"
OUTPUT_FILE = "data/cleaned.csv"

TARGET_COLUMN = "default_payment_next_month"


# ==============================
# 2. LOAD RAW DATASET
# ==============================

print("\n[1] Loading raw dataset...")

if not os.path.exists(RAW_FILE):
    raise FileNotFoundError(
        f"Dataset not found: {RAW_FILE}"
    )

df = pd.read_excel(RAW_FILE, header=1)

print(f"Raw dataset shape: {df.shape}")


# ==============================
# 3. CLEAN COLUMN NAMES
# ==============================

print("\n[2] Cleaning column names...")

df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.lower()
    .str.replace(r"[\s/\-]+", "_", regex=True)
    .str.replace(r"_+", "_", regex=True)
    .str.strip("_")
)

print("Columns:")
print(df.columns.tolist())


# ==============================
# 4. REMOVE UNNECESSARY COLUMNS
# ==============================

print("\n[3] Removing unnecessary columns...")

unnamed_columns = [
    col for col in df.columns
    if col.startswith("unnamed")
]

if unnamed_columns:
    df = df.drop(columns=unnamed_columns)

    print("Removed columns:", unnamed_columns)

# Remove completely empty columns

df = df.dropna(axis=1, how="all")

if df.columns.duplicated().any():
    raise ValueError("Duplicate column names detected.")


# ==============================
# 5. IDENTIFY TARGET COLUMN
# ==============================

print("\n[4] Identifying target column...")

if TARGET_COLUMN not in df.columns:

    candidates = [
        col for col in df.columns
        if "default" in col.lower()
    ]

    if len(candidates) != 1:
        raise ValueError(
            "Target column could not be uniquely identified."
        )

    df = df.rename(
        columns={candidates[0]: TARGET_COLUMN}
    )

print(f"Target column: {TARGET_COLUMN}")


# ==============================
# 6. CONVERT NUMERICAL VALUES
# ==============================

print("\n[5] Converting columns to numerical values...")

for column in df.columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Replace infinite values

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)


# ==============================
# 7. VALIDATE TARGET COLUMN
# ==============================

print("\n[6] Validating target column...")

before = len(df)

# Keep only valid binary target values

df = df[
    df[TARGET_COLUMN].isin([0, 1])
].copy()

df[TARGET_COLUMN] = (
    df[TARGET_COLUMN].astype(int)
)

removed = before - len(df)

print(f"Invalid target records removed: {removed}")

if df[TARGET_COLUMN].nunique() != 2:
    raise ValueError(
        "Dataset must contain both target classes."
    )


# ==============================
# 8. HANDLE DUPLICATES AND ID
# ==============================

print("\n[7] Checking duplicate records...")

# Remove exact duplicate raw records

duplicate_count = df.duplicated().sum()

df = df.drop_duplicates()

print(f"Exact duplicates removed: {duplicate_count}")

# Validate and remove customer ID

if "id" in df.columns:

    if df["id"].dropna().duplicated().any():
        raise ValueError(
            "Conflicting duplicate customer IDs detected."
        )

    df = df.drop(columns=["id"])

    print("ID column removed.")

# Identical features and target may belong
# to different customers, so report them
# rather than automatically deleting them.

duplicate_count = df.duplicated().sum()

print(
    f"Identical records after ID removal: "
    f"{duplicate_count}"
)


# ==============================
# 9. VALIDATE REQUIRED FEATURES
# ==============================

print("\n[8] Validating required features...")

PAY_STATUS_COLUMNS = [
    "pay_0",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6"
]

BILL_COLUMNS = [
    f"bill_amt{i}" for i in range(1, 7)
]

PAYMENT_COLUMNS = [
    f"pay_amt{i}" for i in range(1, 7)
]

REQUIRED_FEATURES = [
    "limit_bal",
    "sex",
    "education",
    "marriage",
    "age"
] + PAY_STATUS_COLUMNS + BILL_COLUMNS + PAYMENT_COLUMNS

missing_columns = [
    col for col in REQUIRED_FEATURES
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required features missing: {missing_columns}"
    )

print("All required features are available.")


# ==============================
# 10. HANDLE CATEGORICAL VALUES
# ==============================

print("\n[9] Cleaning categorical values...")

# Education:
# 1 = Graduate school
# 2 = University
# 3 = High school
# 4 = Others

df["education"] = df["education"].replace({
    0: 4,
    5: 4,
    6: 4
})

df.loc[
    ~df["education"].isin([1, 2, 3, 4]),
    "education"
] = np.nan


# Marriage:
# 1 = Married
# 2 = Single
# 3 = Others

df["marriage"] = df["marriage"].replace({
    0: 3
})

df.loc[
    ~df["marriage"].isin([1, 2, 3]),
    "marriage"
] = np.nan


# Validate sex category

df.loc[
    ~df["sex"].isin([1, 2]),
    "sex"
] = np.nan

print("Categorical values cleaned.")


# ==============================
# 11. HANDLE INVALID VALUES
# ==============================

print("\n[10] Checking invalid feature values...")

# Credit limit must be positive

df.loc[
    df["limit_bal"] <= 0,
    "limit_bal"
] = np.nan


# Validate age

df.loc[
    (df["age"] < 18) | (df["age"] > 100),
    "age"
] = np.nan


# Validate repayment status
# Preserve meaningful negative status values

for column in PAY_STATUS_COLUMNS:

    df.loc[
        ~df[column].isin(range(-2, 10)),
        column
    ] = np.nan


# Payment amounts should not be negative

for column in PAYMENT_COLUMNS:

    df.loc[
        df[column] < 0,
        column
    ] = np.nan


# IMPORTANT:
# Negative bill amounts are preserved.
# They may represent credit balances
# or overpayments.

print("Invalid feature values converted to NaN.")


# ==============================
# 12. CHECK MISSING VALUES
# ==============================

print("\n[11] Checking missing values...")

missing_values = df.isnull().sum()

total_missing = missing_values.sum()

print(f"Total missing values: {total_missing}")

if total_missing > 0:

    print("\nMissing values by column:")

    print(
        missing_values[missing_values > 0]
    )

    print(
        "\nMissing feature values will be handled "
        "inside the model training pipeline."
    )

else:
    print("No missing values found.")


# IMPORTANT:
# Do not calculate median or mode here.
# Imputation must be fitted using training
# data only to prevent data leakage.


# ==============================
# 13. OUTLIER ANALYSIS
# ==============================

print("\n[12] Checking potential outliers...")

CONTINUOUS_COLUMNS = [
    "age",
    "limit_bal"
] + BILL_COLUMNS + PAYMENT_COLUMNS

outlier_summary = {}

for column in CONTINUOUS_COLUMNS:

    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = (
        (df[column] < lower) |
        (df[column] > upper)
    ).sum()

    outlier_summary[column] = int(outliers)

    if outliers > 0:

        print(
            f"{column}: "
            f"{outliers} potential outliers"
        )

# Do not remove or cap valid financial outliers.
# Random Forest and XGBoost can handle
# extreme numerical values.


# ==============================
# 14. ARRANGE FINAL DATASET
# ==============================

print("\n[13] Preparing final dataset...")

df = df[
    REQUIRED_FEATURES + [TARGET_COLUMN]
]

df = df.reset_index(drop=True)


# ==============================
# 15. SAVE CLEANED DATASET
# ==============================

print("\n[14] Saving cleaned dataset...")

os.makedirs("data", exist_ok=True)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"Saved to: {OUTPUT_FILE}")


# ==============================
# 16. FINAL DATASET INFORMATION
# ==============================

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETE")
print("=" * 60)

print(f"\nFinal shape: {df.shape}")

print(f"Total records: {len(df)}")

print(f"Number of features: {df.shape[1] - 1}")

print(f"\nTarget column: {TARGET_COLUMN}")

print("\nTarget distribution:")

print(df[TARGET_COLUMN].value_counts())

print("\nTarget distribution percentage:")

print(
    df[TARGET_COLUMN]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nMissing values:")

print(df.isnull().sum().sum())

print("\nFinal columns:")

for column in df.columns:
    print(f"  - {column}")

print("\nData types:")

print(df.dtypes)

print("\nFirst 5 rows:")

print(df.head())

print("\nClean dataset created successfully.")
