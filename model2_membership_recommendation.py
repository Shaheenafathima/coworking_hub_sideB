"""
MODEL 2: MEMBERSHIP RECOMMENDATION SYSTEM
Run from the DA_PROJECT folder:
    python .\model2_membership_recommendation.py

What it does:
1. Trains and evaluates several classifiers using the labelled dataset.
2. Saves the best model.
3. Recommends a plan for every customer in the dataset.
4. Lets you search for a customer by ID and get a recommendation.
5. Lets you enter a new customer's activity details and get a recommendation.

Important: recommendations learn patterns in the dataset's `recommended_plan`
labels. They are not proof that a plan is objectively best or cheapest.
"""
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

try:
    import shap
except ImportError:
    shap = None

warnings.filterwarnings("ignore", category=FutureWarning)

BASE = Path(__file__).resolve().parent
DATA = BASE / "2_membership_recommendation_dataset.csv"
OUT = BASE / "models_ml" / "membership_recommendation"
TARGET = "recommended_plan"
SEED = 42

ID_CANDIDATES = ["member_id", "customer_id", "user_id", "id", "customerid", "memberid"]
BLOCKED_EXACT = {
    "member_id", "customer_id", "user_id", "id", "index",
    "potential_saving", "upgrade_or_downgrade", "estimated_current_cost",
    "recommended_plan", "recommendation", "target", "label"
}
BLOCKED_FRAGMENTS = (
    "recommend", "saving", "upgrade", "downgrade",
    "current_cost", "target", "label", "plan_suggest"
)


def find_id_column(df):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for candidate in ID_CANDIDATES:
        if candidate in lookup:
            return lookup[candidate]
    return None


def prepare_features(df, feature_columns, numeric_columns, categorical_columns):
    """Return features in the exact training column order."""
    X = df.copy()
    for col in feature_columns:
        if col not in X.columns:
            X[col] = np.nan
    X = X[feature_columns].copy()
    for col in numeric_columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    for col in categorical_columns:
        X[col] = X[col].map(lambda v: np.nan if pd.isna(v) or str(v).strip() == ""
                            else str(v).strip())
    return X


def build_pipeline(numeric_columns, categorical_columns, estimator):
    transformers = []
    if numeric_columns:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_columns
        ))
    if categorical_columns:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]),
            categorical_columns
        ))
    preprocess = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("preprocess", preprocess), ("model", estimator)])



def explain_recommendation_with_shap(model, row, feature_columns, numeric_columns,
                                     categorical_columns, background_rows):
    """Return top original input features influencing the predicted class probability."""
    if shap is None:
        print("\nSHAP is not installed. Install it with: python -m pip install shap")
        return []
    try:
        preprocess = model.named_steps["preprocess"]
        estimator = model.named_steps["model"]
        X_input = prepare_features(row, feature_columns, numeric_columns, categorical_columns)
        X_background = prepare_features(
            background_rows[feature_columns].head(30),
            feature_columns, numeric_columns, categorical_columns
        )
        transformed_background = preprocess.transform(X_background)
        transformed_input = preprocess.transform(X_input)
        transformed_names = preprocess.get_feature_names_out()
        predicted_label = str(model.predict(X_input)[0])
        class_index = list(estimator.classes_).index(predicted_label)

        def selected_probability(matrix):
            return estimator.predict_proba(matrix)[:, class_index]

        explainer = shap.Explainer(selected_probability, transformed_background)
        explanation = explainer(
            transformed_input,
            max_evals=max(2 * transformed_background.shape[1] + 1, 100)
        )
        values = np.asarray(explanation.values)
        if values.ndim == 3:
            contributions = values[0, :, class_index]
        elif values.ndim == 2:
            contributions = values[0, :]
        else:
            raise ValueError(f"Unexpected SHAP output shape: {values.shape}")

        totals = {col: 0.0 for col in feature_columns}
        for encoded_name, contribution in zip(transformed_names, contributions):
            raw_name = encoded_name.split("__", 1)[-1]
            match = None
            for original in sorted(feature_columns, key=len, reverse=True):
                if raw_name == original or raw_name.startswith(original + "_"):
                    match = original
                    break
            if match is None:
                match = raw_name
            totals[match] = totals.get(match, 0.0) + float(contribution)
        return sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)[:5]
    except Exception as exc:
        print(f"\nSHAP could not explain this prediction: {exc}")
        print("The predicted membership plan is still available.")
        return []


def print_shap_reasons(model, row, feature_columns, numeric_columns,
                       categorical_columns, background_rows):
    reasons = explain_recommendation_with_shap(
        model, row, feature_columns, numeric_columns, categorical_columns, background_rows
    )
    if reasons:
        print("\nSHAP explanation — strongest features influencing this prediction:")
        for feature, contribution in reasons:
            effect = "supports" if contribution > 0 else "reduces"
            print(f"  - {feature}: {effect} the predicted plan probability "
                  f"(contribution {contribution:+.4f})")
        print("These are model contributions, not proof of causation.")


def show_recommendation(model, row, feature_columns, numeric_columns, categorical_columns, background_rows):
    X = prepare_features(row, feature_columns, numeric_columns, categorical_columns)
    probabilities = model.predict_proba(X)[0]
    classes = model.named_steps["model"].classes_
    ranked = sorted(zip(classes, probabilities), key=lambda pair: pair[1], reverse=True)
    print("\n" + "=" * 64)
    print("MEMBERSHIP PLAN RECOMMENDATION")
    print("=" * 64)
    print(f"Recommended plan: {ranked[0][0]}")
    print(f"Model confidence for this predicted plan: {ranked[0][1] * 100:.1f}%")
    print("\nOther possible plans:")
    for plan, prob in ranked[1:3]:
        print(f"  - {plan}: {prob * 100:.1f}%")
    print("\nNote: confidence is the model's estimated probability, not a guarantee.")
    print("Check actual plan price, facilities, and customer requirements before assigning.")
    print("=" * 64)


def prompt_new_customer(feature_columns, numeric_columns, categorical_columns, training_df):
    print("\nEnter the new customer's activity/profile details.")
    print("Press Enter to leave a value blank; the model will impute a typical value.")
    print("For categorical fields, example values are shown when available.\n")
    values = {}
    for col in feature_columns:
        if col in numeric_columns:
            while True:
                raw = input(f"{col} (number, blank if unknown): ").strip()
                if not raw:
                    values[col] = np.nan
                    break
                try:
                    values[col] = float(raw)
                    break
                except ValueError:
                    print("Please enter a number, or press Enter to leave it blank.")
        else:
            examples = training_df[col].dropna().astype(str).value_counts().head(5).index.tolist()
            hint = ", ".join(examples)
            raw = input(f"{col}" + (f" [examples: {hint}]" if hint else "") + ": ").strip()
            values[col] = raw if raw else np.nan
    return pd.DataFrame([values], columns=feature_columns)


def interactive_menu(df, model, feature_columns, numeric_columns, categorical_columns, id_col):
    while True:
        print("\n" + "-" * 64)
        print("MEMBERSHIP RECOMMENDATION MENU")
        print("1. Recommend a plan for a customer ID in the dataset")
        print("2. Recommend plans for all customers in the dataset (exported CSV)")
        print("3. Recommend a plan for a NEW customer")
        print("4. Exit")
        choice = input("Choose 1, 2, 3, or 4: ").strip()

        if choice == "1":
            if not id_col:
                print("No recognised customer ID column was found in the dataset.")
                print("Use option 3 to enter a new customer's details.")
                continue
            customer_id = input(f"Enter {id_col}: ").strip()
            matches = df[df[id_col].astype(str).str.strip() == customer_id]
            if matches.empty:
                print(f"No customer with {id_col}={customer_id!r} was found.")
                print("Use option 3 if this is a new customer.")
                continue
            source_row = matches.iloc[[0]]
            feature_row = source_row[feature_columns]
            if TARGET in source_row.columns:
                print(f"Existing dataset label (for reference): {source_row.iloc[0][TARGET]}")
            show_recommendation(model, feature_row, feature_columns, numeric_columns, categorical_columns, df)

        elif choice == "2":
            result_path = OUT / "all_customer_membership_recommendations.csv"
            result = df.copy()
            X_all = prepare_features(result, feature_columns, numeric_columns, categorical_columns)
            probs = model.predict_proba(X_all)
            classes = model.named_steps["model"].classes_
            result["predicted_recommended_plan"] = model.predict(X_all)
            result["recommendation_confidence_percent"] = np.max(probs, axis=1) * 100
            for idx, plan in enumerate(classes):
                safe_name = str(plan).strip().lower().replace(" ", "_")
                result[f"probability_{safe_name}_percent"] = probs[:, idx] * 100
            result.to_csv(result_path, index=False)
            print(f"\nSaved recommendations for {len(result)} customers to:\n{result_path}")
            print("\nPreview:")
            cols = ([id_col] if id_col else []) + [TARGET, "predicted_recommended_plan",
                    "recommendation_confidence_percent"]
            cols = [c for c in cols if c and c in result.columns]
            print(result[cols].head(10).to_string(index=False))

        elif choice == "3":
            new_row = prompt_new_customer(feature_columns, numeric_columns, categorical_columns, df)
            show_recommendation(model, new_row, feature_columns, numeric_columns, categorical_columns, df)
            save = input("Save this new customer's input and recommendation to CSV? (y/n): ").strip().lower()
            if save == "y":
                X_new = prepare_features(new_row, feature_columns, numeric_columns, categorical_columns)
                probs = model.predict_proba(X_new)[0]
                classes = model.named_steps["model"].classes_
                predicted = model.predict(X_new)[0]
                output = new_row.copy()
                output["predicted_recommended_plan"] = predicted
                output["recommendation_confidence_percent"] = float(np.max(probs) * 100)
                for plan, prob in zip(classes, probs):
                    safe_name = str(plan).strip().lower().replace(" ", "_")
                    output[f"probability_{safe_name}_percent"] = float(prob * 100)
                save_path = OUT / "new_customer_recommendation.csv"
                output.to_csv(save_path, index=False)
                print(f"Saved to: {save_path}")

        elif choice == "4":
            print("Exiting Membership Recommendation System.")
            break
        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")


def main():
    print("=" * 72)
    print("MODEL 2: MEMBERSHIP RECOMMENDATION SYSTEM")
    print("=" * 72)
    if not DATA.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA}\nPlace {DATA.name} in the same folder as this script."
        )
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    df.columns = [str(c).strip() for c in df.columns]
    if TARGET not in df.columns:
        raise ValueError(f"Required target column {TARGET!r} not found. Columns: {df.columns.tolist()}")
    if df.empty:
        raise ValueError("Dataset has no rows.")

    id_col = find_id_column(df)
    print(f"Dataset rows: {len(df)}")
    print("SHAP explanations: enabled" if shap is not None else "SHAP explanations: package not installed")
    print(f"Customer ID column: {id_col if id_col else 'not detected'}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"Missing values: {int(df.isna().sum().sum())}")

    labelled = df.dropna(subset=[TARGET]).copy()
    labelled[TARGET] = labelled[TARGET].astype(str).str.strip()
    labelled = labelled[labelled[TARGET].ne("")].copy()
    if labelled[TARGET].nunique() < 2:
        raise ValueError("At least two different recommended_plan labels are needed.")

    feature_columns = [
        c for c in labelled.columns
        if c != TARGET
        and c.lower() not in BLOCKED_EXACT
        and not any(fragment in c.lower() for fragment in BLOCKED_FRAGMENTS)
    ]
    if not feature_columns:
        raise ValueError("No usable features remain after excluding IDs and recommendation-derived columns.")

    X = labelled[feature_columns].copy()
    y = labelled[TARGET].copy()
    numeric_columns = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [c for c in feature_columns if c not in numeric_columns]
    X = prepare_features(X, feature_columns, numeric_columns, categorical_columns)

    print("\nFeatures used to learn plan preferences:")
    for col in feature_columns:
        print(" -", col)

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=stratify
    )
    estimators = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SEED
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample",
            random_state=SEED, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, random_state=SEED
        )
    }
    results = []
    for name, estimator in estimators.items():
        print(f"\nTraining and evaluating {name}...")
        pipe = build_pipeline(numeric_columns, categorical_columns, estimator)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_test, pred, average="weighted", zero_division=0)
        })

    scores = pd.DataFrame(results).sort_values(
        ["macro_f1", "accuracy"], ascending=False
    ).reset_index(drop=True)
    scores.to_csv(OUT / "membership_model_comparison.csv", index=False)
    best_name = scores.iloc[0]["model"]
    estimator = estimators[best_name]
    final_model = build_pipeline(numeric_columns, categorical_columns, estimator)
    # Fit the chosen model on all labelled rows for customer-facing recommendations.
    final_model.fit(X, y)
    model_path = OUT / "membership_recommendation_pipeline.joblib"
    joblib.dump(final_model, model_path)
    metadata = {
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "target_classes": list(final_model.named_steps["model"].classes_),
        "id_column": id_col
    }
    joblib.dump(metadata, OUT / "membership_recommendation_metadata.joblib")

    print("\nMODEL COMPARISON (held-out 20% test set)")
    print(scores.to_string(index=False))
    print(f"\nSelected model: {best_name}")
    print("\nHeld-out test classification report:")
    # Recreate a held-out pipeline for a report that reflects test rows, rather than final refit.
    report_pipe = build_pipeline(numeric_columns, categorical_columns, estimators[best_name])
    report_pipe.fit(X_train, y_train)
    test_predictions = report_pipe.predict(X_test)
    print(classification_report(y_test, test_predictions, zero_division=0))
    print(f"\nSaved model: {model_path}")

    # Generate recommendations for every row. These are model predictions, not ground truth.
    all_features = prepare_features(df, feature_columns, numeric_columns, categorical_columns)
    all_predictions = final_model.predict(all_features)
    all_probabilities = final_model.predict_proba(all_features)
    classes = final_model.named_steps["model"].classes_
    all_result = df.copy()
    all_result["predicted_recommended_plan"] = all_predictions
    all_result["recommendation_confidence_percent"] = np.max(all_probabilities, axis=1) * 100
    for idx, plan in enumerate(classes):
        safe_name = str(plan).strip().lower().replace(" ", "_")
        all_result[f"probability_{safe_name}_percent"] = all_probabilities[:, idx] * 100
    all_path = OUT / "all_customer_membership_recommendations.csv"
    all_result.to_csv(all_path, index=False)
    print(f"\nCreated recommendations for {len(all_result)} dataset rows:")
    print(all_path)
    preview_cols = ([id_col] if id_col else []) + ([TARGET] if TARGET in all_result else []) + [
        "predicted_recommended_plan", "recommendation_confidence_percent"
    ]
    preview_cols = [c for c in preview_cols if c and c in all_result.columns]
    print("\nRecommendation preview:")
    print(all_result[preview_cols].head(10).to_string(index=False))

    print("\nNow opening the interactive recommendation menu.")
    interactive_menu(df, final_model, feature_columns, numeric_columns, categorical_columns, id_col)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nMODEL 2 FAILED: {type(exc).__name__}: {exc}")
        raise
