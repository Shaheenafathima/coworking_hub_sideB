
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / "4_workspace_utilization_dataset.csv"

OUTPUT_DIR = BASE_DIR / "model4_ml_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "utilization_rate"
DATE_COLUMN = "date"

RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {CSV_PATH}\n"
        "Place this Python file beside the dataset CSV."
    )

df = pd.read_csv(CSV_PATH, low_memory=False)
df.columns = df.columns.astype(str).str.strip()

required_columns = [
    "date",
    "hour",
    "workspace_type",
    "total_capacity",
    "utilization_rate",
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["utilization_rate"] = pd.to_numeric(
    df["utilization_rate"], errors="coerce"
)

original_rows = len(df)

df = df.dropna(
    subset=["date", "utilization_rate"]
).copy()

df = df.sort_values("date").reset_index(drop=True)

if df.empty:
    raise ValueError("No valid rows remain after data validation.")

if not df["utilization_rate"].between(0, 1).all():
    raise ValueError(
        "utilization_rate must be between 0 and 1. "
        "Check the target values before training."
    )

if df["date"].nunique() < 5:
    raise ValueError(
        "Not enough distinct dates for chronological evaluation."
    )

print("Dataset loaded successfully.")
print("Original rows:", original_rows)
print("Valid rows:", len(df))
print("Date range:", df["date"].min().date(),
      "to", df["date"].max().date())
print("Target:", TARGET)


# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

# Calendar features are available before a future date.
df["calendar_year"] = df["date"].dt.year
df["calendar_month"] = df["date"].dt.month
df["calendar_day"] = df["date"].dt.day
df["calendar_day_of_week"] = df["date"].dt.dayofweek
df["calendar_is_weekend"] = (
    df["date"].dt.dayofweek >= 5
).astype(int)

# Use only features that can reasonably be known in advance.
# Exclude same-period occupancy, booking activity, revenue,
# and utilization_level to reduce target leakage.

candidate_features = [
    "calendar_year",
    "calendar_month",
    "calendar_day",
    "calendar_day_of_week",
    "calendar_is_weekend",
    "hour",
    "workspace_type",
    "total_capacity",
    "is_holiday",
    "is_event_day",
    "is_exam_season",
]

features = [
    col for col in candidate_features if col in df.columns
]

if not features:
    raise ValueError("No eligible input features were found.")

print("\nFeatures used:")
for feature in features:
    print("-", feature)

print("\nExcluded from input features:")
print(
    "occupied_units, bookings_made, bookings_cancelled, "
    "walk_ins, no_shows, active_members, revenue, "
    "utilization_level, utilization_rate"
)


# --------------------------------------------------
# 4. CHRONOLOGICAL TRAIN-TEST SPLIT
# --------------------------------------------------

# Use the first 80% of distinct dates for training and
# the final 20% for testing. Do not randomly split rows.

unique_dates = np.sort(df["date"].dropna().unique())

split_index = int(len(unique_dates) * 0.80)
split_index = max(1, min(split_index, len(unique_dates) - 1))

cutoff_date = pd.Timestamp(unique_dates[split_index])

train_df = df[df["date"] < cutoff_date].copy()
test_df = df[df["date"] >= cutoff_date].copy()

if train_df.empty or test_df.empty:
    raise ValueError("Training or testing data is empty.")

X_train = train_df[features]
y_train = train_df[TARGET]

X_test = test_df[features]
y_test = test_df[TARGET]

print("\nChronological split completed.")
print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))
print("Training period:",
      train_df["date"].min().date(), "to",
      train_df["date"].max().date())
print("Testing period:",
      test_df["date"].min().date(), "to",
      test_df["date"].max().date())


# --------------------------------------------------
# 5. PREPROCESSING
# --------------------------------------------------

categorical_features = [
    col for col in features
    if (
        pd.api.types.is_object_dtype(X_train[col])
        or pd.api.types.is_string_dtype(X_train[col])
        or isinstance(X_train[col].dtype, pd.CategoricalDtype)
    )
]

numeric_features = [
    col for col in features
    if col not in categorical_features
]

print("\nNumeric features:", numeric_features)
print("Categorical features:", categorical_features)

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
])


# --------------------------------------------------
# 6. BASELINE MODEL
# --------------------------------------------------

# Baseline predicts the average utilization in the training set.
baseline_predictions = np.full(
    len(y_test), y_train.mean()
)


# --------------------------------------------------
# 7. TRAIN RANDOM FOREST REGRESSION MODEL
# --------------------------------------------------

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )),
])

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# The target is a rate between 0 and 1.
predictions = np.clip(predictions, 0, 1)

print("Model training completed.")


# --------------------------------------------------
# 8. EVALUATION
# --------------------------------------------------

def evaluate(actual, predicted):
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
        "R2": float(r2_score(actual, predicted)),
    }


baseline_metrics = evaluate(
    y_test, baseline_predictions
)

model_metrics = evaluate(
    y_test, predictions
)

print("\n========== MODEL EVALUATION ==========")

print("\nBaseline:")
for metric, value in baseline_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nRandom Forest:")
for metric, value in model_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nMetric interpretation:")
print("MAE  : Average absolute prediction error; lower is better.")
print("RMSE : Penalizes larger errors; lower is better.")
print("R2   : Relative fit against a test-set mean baseline; "
      "higher is generally better.")


# --------------------------------------------------
# 9. SAVE EVALUATION RESULTS
# --------------------------------------------------

metrics = {
    "model_name": "Random Forest Regressor",
    "target": TARGET,
    "dataset": CSV_PATH.name,
    "original_rows": int(original_rows),
    "valid_rows": int(len(df)),
    "distinct_dates": int(len(unique_dates)),
    "features": features,
    "train_rows": int(len(train_df)),
    "test_rows": int(len(test_df)),
    "train_start_date": str(train_df["date"].min().date()),
    "train_end_date": str(train_df["date"].max().date()),
    "test_start_date": str(test_df["date"].min().date()),
    "test_end_date": str(test_df["date"].max().date()),
    "baseline_metrics": baseline_metrics,
    "random_forest_metrics": model_metrics,
    "data_provenance_note": (
        "Dataset provenance is unverified. Metrics describe this dataset "
        "and do not establish real-world predictive performance."
    ),
}

with open(
    OUTPUT_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

comparison = pd.DataFrame([
    {"Model": "Training Mean Baseline", **baseline_metrics},
    {"Model": "Random Forest", **model_metrics},
])

comparison.to_csv(
    OUTPUT_DIR / "metrics_comparison.csv",
    index=False
)


# --------------------------------------------------
# 10. SAVE TEST PREDICTIONS
# --------------------------------------------------

results = test_df[
    ["date", "hour", "workspace_type", TARGET]
].copy()

results.rename(
    columns={TARGET: "actual_utilization_rate"},
    inplace=True
)

results["baseline_prediction"] = baseline_predictions
results["predicted_utilization_rate"] = predictions

results["absolute_error"] = np.abs(
    results["actual_utilization_rate"]
    - results["predicted_utilization_rate"]
)

results.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)


# --------------------------------------------------
# 11. SAVE TRAINED MODEL
# --------------------------------------------------

model_path = (
    OUTPUT_DIR / "workspace_utilization_random_forest.joblib"
)

joblib.dump(model, model_path)

print("\nTrained model saved:", model_path)


# --------------------------------------------------
# 12. ACTUAL VS PREDICTED GRAPH
# --------------------------------------------------

plt.figure(figsize=(7, 6))

plt.scatter(y_test, predictions, alpha=0.35)
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("Actual Utilization Rate")
plt.ylabel("Predicted Utilization Rate")
plt.title("Workspace Utilization: Actual vs Predicted")

plt.xlim(0, 1)
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted.png",
    dpi=150
)
plt.close()


# --------------------------------------------------
# 13. PREDICTION ERROR GRAPH
# --------------------------------------------------

errors = y_test.to_numpy() - predictions

plt.figure(figsize=(7, 5))

plt.hist(errors, bins=30)

plt.xlabel("Actual - Predicted Utilization Rate")
plt.ylabel("Number of Test Rows")
plt.title("Prediction Error Distribution")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "prediction_error_distribution.png",
    dpi=150
)
plt.close()


# --------------------------------------------------
# 14. FEATURE IMPORTANCE
# --------------------------------------------------

fitted_preprocessor = model.named_steps["preprocessor"]
random_forest = model.named_steps["regressor"]

try:
    transformed_names = (
        fitted_preprocessor.get_feature_names_out()
    )

    importance_df = pd.DataFrame({
        "feature": transformed_names,
        "importance": random_forest.feature_importances_,
    }).sort_values("importance", ascending=False)

    importance_df.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False
    )

    top_features = importance_df.head(15).sort_values(
        "importance", ascending=True
    )

    plt.figure(figsize=(9, 6))

    plt.barh(
        top_features["feature"],
        top_features["importance"]
    )

    plt.xlabel("Feature Importance")
    plt.title("Top 15 Workspace Utilization Features")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "feature_importance.png",
        dpi=150
    )
    plt.close()

except Exception as error:
    print("Feature importance export failed:", error)


# --------------------------------------------------
# 15. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("MODEL 4A WORKSPACE UTILIZATION PREDICTION")
print("=" * 55)

print("Training finished successfully.")
print("Target:", TARGET)
print("Algorithm: Random Forest Regression")
print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))
print("Output directory:", OUTPUT_DIR)

print("\nSaved files:")
for output_file in sorted(OUTPUT_DIR.iterdir()):
    print("-", output_file.name)

print("\nOriginal CSV files were not modified.")
print("Other project models were not modified.")
print(
    "\nImportant: inspect the test metrics before claiming that "
    "Random Forest performs better than the baseline."
)
