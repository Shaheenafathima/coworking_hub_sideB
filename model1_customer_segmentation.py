"""Model 1: Customer Segmentation for Creative Co-working Hub

Run from the folder containing 1_customer_segmentation_dataset.csv:
    python model1_customer_segmentation.py

Outputs are written to models_ml/customer_segmentation/.
The script uses unsupervised K-Means; it does not require ground-truth labels.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import os
import platform
import subprocess
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------- Configuration ----------------------------
RANDOM_STATE = 42
MIN_K = 2
MAX_K = 8
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "1_customer_segmentation_dataset.csv"
OUTPUT_DIR = BASE_DIR / "models_ml" / "customer_segmentation"

NUMERIC_FEATURES = [
    "age", "membership_duration_months", "monthly_spending", "visit_frequency",
    "avg_visit_duration_hours", "workspace_booking_count", "average_booking_hours",
    "meeting_room_hours", "peak_hour_visit_ratio", "weekend_visit_ratio",
    "event_participation_count", "networking_sessions_attended", "guest_invites",
    "addon_spending", "days_since_last_visit", "feedback_rating",
]
CATEGORICAL_FEATURES = [
    "profession", "industry", "membership_type", "attendance_type",
    "preferred_workspace", "membership_status",
]
PROFILE_FEATURES = [
    "monthly_spending", "visit_frequency", "avg_visit_duration_hours",
    "workspace_booking_count", "meeting_room_hours", "event_participation_count",
    "networking_sessions_attended", "guest_invites", "weekend_visit_ratio",
    "feedback_rating", "days_since_last_visit", "membership_duration_months",
]


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(f" {title}")
    print("=" * 78)


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))


def make_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
    ], remainder="drop", verbose_feature_names_out=False)


def describe_cluster(row: pd.Series, overall: pd.Series) -> str:
    """Create a cautious, rule-based label from relative behavioural averages."""
    spend_high = row["monthly_spending"] >= overall["monthly_spending"] * 1.15
    visits_high = row["visit_frequency"] >= overall["visit_frequency"] * 1.15
    events_high = row["event_participation_count"] >= overall["event_participation_count"] * 1.20
    recent = row["days_since_last_visit"] <= overall["days_since_last_visit"] * 0.80
    if spend_high and visits_high:
        return "High-value, frequent users"
    if events_high:
        return "Community-oriented users"
    if visits_high or recent:
        return "Engaged workspace users"
    if row["days_since_last_visit"] >= overall["days_since_last_visit"] * 1.20:
        return "At-risk / less-recent users"
    if row["monthly_spending"] < overall["monthly_spending"] * 0.85:
        return "Budget-conscious users"
    return "Moderate-engagement users"


def main() -> int:
    section("MODEL 1 | CUSTOMER SEGMENTATION")
    print("Purpose : Group members by similar workspace and membership behaviour.")
    print("Method  : K-Means clustering (unsupervised learning; no target column needed).")
    print(f"Dataset : {DATA_FILE.resolve()}")
    print(f"Outputs : {OUTPUT_DIR.resolve()}")

    if not DATA_FILE.exists():
        print("\nERROR: Dataset file was not found.")
        print("Place 1_customer_segmentation_dataset.csv beside this script, or update DATA_FILE.")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_FILE)
    require_columns(df, ["member_id", *NUMERIC_FEATURES, *CATEGORICAL_FEATURES])

    section("1. DATASET QUALITY CHECK")
    print(f"Rows (members)       : {len(df):,}")
    print(f"Columns              : {df.shape[1]}")
    print(f"Duplicate rows       : {int(df.duplicated().sum())}")
    if "member_id" in df.columns:
        print(f"Duplicate member IDs : {int(df['member_id'].duplicated().sum())}")
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        print("Missing values       : none")
    else:
        print("Missing values       :")
        for col, count in missing.items():
            print(f"  - {col:<32} {count:>4} ({count / len(df):5.1%})")
    print("\nImportant: missing numeric values are median-imputed; categorical values use the most frequent category.")
    print("member_id is retained for reporting, but is NOT used as a clustering feature.")

    # Duplicate rows can distort clustering, so warn rather than silently dropping members.
    if df.empty:
        print("ERROR: Dataset has no rows.")
        return 1

    section("2. PREPROCESSING")
    preprocessor = make_preprocessor()
    X = preprocessor.fit_transform(df)
    X = np.asarray(X, dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("Preprocessing produced non-finite values. Check dataset columns and values.")
    feature_names = preprocessor.get_feature_names_out()
    print(f"Numeric behaviour features : {len(NUMERIC_FEATURES)}")
    print(f"Categorical features       : {len(CATEGORICAL_FEATURES)}")
    print(f"Encoded model features     : {X.shape[1]}")
    print("Scaling applied            : yes (numeric features standardized)")
    print("Categorical encoding       : one-hot encoding")

    section("3. CHOOSING THE NUMBER OF CLUSTERS")
    max_k = min(MAX_K, len(df) - 1)
    if max_k < MIN_K:
        print("ERROR: Not enough rows to test clustering.")
        return 1
    ks = list(range(MIN_K, max_k + 1))
    results = []
    fitted_models = {}
    for k in ks:
        model = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        # Silhouette is evaluated on all rows; 2,000 rows is manageable for this dataset.
        sil = silhouette_score(X, labels)
        db = davies_bouldin_score(X, labels)
        ch = calinski_harabasz_score(X, labels)
        results.append({"k": k, "inertia": model.inertia_, "silhouette": sil,
                        "davies_bouldin": db, "calinski_harabasz": ch,
                        "smallest_cluster_pct": pd.Series(labels).value_counts(normalize=True).min() * 100})
        fitted_models[k] = model

    score_df = pd.DataFrame(results)
    print("\nHow to read these metrics:")
    print("  Silhouette: closer to 1 is better; around 0 means overlapping clusters.")
    print("  Davies-Bouldin: lower is better. Calinski-Harabasz: higher is generally better.")
    print("\n" + score_df.to_string(index=False, formatters={
        "inertia": "{:,.1f}".format, "silhouette": "{:.3f}".format,
        "davies_bouldin": "{:.3f}".format, "calinski_harabasz": "{:,.1f}".format,
        "smallest_cluster_pct": "{:.1f}%".format,
    }))

    # Select the best silhouette, but flag tiny clusters / weak separation in the interpretation.
    best_row = score_df.sort_values(["silhouette", "davies_bouldin"], ascending=[False, True]).iloc[0]
    best_k = int(best_row["k"])
    best_model = fitted_models[best_k]
    labels = best_model.labels_
    print(f"\nSelected K = {best_k} because it has the highest silhouette score among tested values.")
    if best_row["silhouette"] < 0.25:
        print("CAUTION: Separation is weak (silhouette below 0.25). Treat segment boundaries as exploratory.")
    elif best_row["silhouette"] < 0.50:
        print("NOTE: Separation is moderate; check the profiles and plots before assigning business meaning.")
    if best_row["smallest_cluster_pct"] < 5:
        print("CAUTION: At least one cluster contains fewer than 5% of members; investigate whether it is useful.")

    score_path = OUTPUT_DIR / "cluster_selection_metrics.csv"
    score_df.to_csv(score_path, index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(score_df["k"], score_df["inertia"], marker="o")
    axes[0].set_title("Elbow curve (lower inertia)")
    axes[0].set_xlabel("Number of clusters (K)"); axes[0].set_ylabel("Inertia")
    axes[1].plot(score_df["k"], score_df["silhouette"], marker="o")
    axes[1].axvline(best_k, linestyle="--", alpha=0.6)
    axes[1].set_title("Silhouette (higher is better)")
    axes[1].set_xlabel("Number of clusters (K)"); axes[1].set_ylabel("Silhouette")
    axes[2].plot(score_df["k"], score_df["davies_bouldin"], marker="o")
    axes[2].set_title("Davies-Bouldin (lower is better)")
    axes[2].set_xlabel("Number of clusters (K)"); axes[2].set_ylabel("Score")
    fig.suptitle("Choosing K for Customer Segmentation", fontsize=14)
    fig.tight_layout()
    selection_plot = OUTPUT_DIR / "m1_cluster_selection.png"
    fig.savefig(selection_plot, dpi=160, bbox_inches="tight")

    section("4. FINAL CLUSTERS AND QUALITY METRICS")
    df["cluster"] = labels
    silhouette = silhouette_score(X, labels)
    db_score = davies_bouldin_score(X, labels)
    ch_score = calinski_harabasz_score(X, labels)
    print(f"Members segmented       : {len(df):,}")
    print(f"Number of clusters      : {best_k}")
    print(f"Silhouette score        : {silhouette:.3f}")
    print(f"Davies-Bouldin index    : {db_score:.3f}")
    print(f"Calinski-Harabasz score : {ch_score:,.1f}")
    print("These are clustering-quality measures, not classification accuracy.")

    section("5. MEMBER SEGMENT PROFILES")
    profile_cols = [c for c in PROFILE_FEATURES if c in df.columns]
    profile = df.groupby("cluster")[profile_cols].mean().round(2)
    profile.insert(0, "member_count", df.groupby("cluster").size())
    profile.insert(1, "member_share_pct", (df.groupby("cluster").size() / len(df) * 100).round(1))
    overall = df[profile_cols].mean(numeric_only=True)
    profile["suggested_segment_name"] = [describe_cluster(profile.loc[c], overall) for c in profile.index]
    print("\nAverage behaviour within each cluster (use these profiles to validate the labels):\n")
    print(profile.to_string())
    print("\nSuggested names are rule-based descriptions, not ground-truth customer types.")
    profile.to_csv(OUTPUT_DIR / "m1_cluster_profiles.csv", index=True)

    section("6. VISUALIZATIONS")
    # PCA is for visualization only; clustering itself uses all preprocessed features.
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_.sum() * 100
    fig, ax = plt.subplots(figsize=(9, 6))
    points = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=18, alpha=0.75)
    ax.set_title(f"Customer Segments (PCA view, K={best_k})")
    ax.set_xlabel("Principal component 1"); ax.set_ylabel("Principal component 2")
    ax.text(0.01, 0.99, f"2 components explain {explained:.1f}% of encoded-feature variance",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox={"boxstyle": "round", "alpha": 0.8})
    legend = ax.legend(*points.legend_elements(), title="Cluster", loc="best")
    ax.add_artist(legend)
    fig.tight_layout()
    pca_path = OUTPUT_DIR / "m1_clusters_pca.png"
    fig.savefig(pca_path, dpi=160, bbox_inches="tight")

    # Plot a compact business-readable profile of core numeric behaviours.
    plot_cols = ["monthly_spending", "visit_frequency", "workspace_booking_count",
                 "event_participation_count", "days_since_last_visit"]
    normalized = df.groupby("cluster")[plot_cols].mean()
    # Standardize cluster means only for a comparable visual scale; raw means remain in the CSV.
    normalized = (normalized - normalized.mean()) / normalized.std(ddof=0).replace(0, 1)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    normalized.T.plot(kind="bar", ax=ax)
    ax.set_title("How clusters differ on key member behaviours")
    ax.set_xlabel("Behaviour (standardized cluster means)")
    ax.set_ylabel("Relative level (z-score)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend(title="Cluster")
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    profile_plot = OUTPUT_DIR / "m1_cluster_behaviour_profile.png"
    fig.savefig(profile_plot, dpi=160, bbox_inches="tight")

    section("7. SAVED OUTPUTS")
    # Save a self-contained preprocessing + KMeans pipeline for later inference.
    final_pipeline = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("kmeans", KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE)),
    ])
    final_pipeline.fit(df)
    joblib.dump(final_pipeline, OUTPUT_DIR / "customer_segmentation_pipeline.joblib")
    df.to_csv(OUTPUT_DIR / "m1_members_with_clusters.csv", index=False)
    pd.DataFrame({"member_id": df["member_id"], "cluster": labels}).to_csv(
        OUTPUT_DIR / "m1_member_cluster_assignments.csv", index=False)
    metrics = pd.DataFrame([{
        "rows": len(df), "selected_k": best_k, "silhouette": silhouette,
        "davies_bouldin": db_score, "calinski_harabasz": ch_score,
        "pca_variance_explained_pct": explained,
    }])
    metrics.to_csv(OUTPUT_DIR / "m1_model_metrics.csv", index=False)
    print(f"1. {OUTPUT_DIR / 'm1_model_metrics.csv'}")
    print(f"2. {OUTPUT_DIR / 'cluster_selection_metrics.csv'}")
    print(f"3. {OUTPUT_DIR / 'm1_cluster_profiles.csv'}")
    print(f"4. {OUTPUT_DIR / 'm1_members_with_clusters.csv'}")
    print(f"5. {OUTPUT_DIR / 'm1_member_cluster_assignments.csv'}")
    print(f"6. {OUTPUT_DIR / 'customer_segmentation_pipeline.joblib'}")
    print(f"7. {selection_plot}")
    print(f"8. {pca_path}")
    print(f"9. {profile_plot}")

    section("8. INTERPRETATION FOR YOUR PROJECT DEMO")
    print("• K-Means groups members with similar measured behaviours; it does not predict a target label.")
    print("• Use the cluster profile table to discuss spending, visits, bookings, events, and recency.")
    print("• Possible business actions: tailor membership offers, engage less-recent members, and plan events.")
    print("• Do not claim that clusters are objectively correct: compare the metrics, profiles, and domain logic.")
    print("• This dataset is the basis of the result; if it is synthetic, state that clearly in the presentation.")

    
    
    # Show charts on normal desktop runs. If there is no graphical display, PNG files are still saved.
    try:
        backend = plt.get_backend().lower()
        if "agg" in backend or "pdf" in backend or "svg" in backend:
            print("This runtime has no interactive graphics display; PNG charts were saved. On your Windows desktop, the plots will open if Matplotlib uses an interactive backend.")
        else:
            plt.show()
    except Exception as exc:
        print(f"Chart display was unavailable ({exc}); PNG charts have been saved instead.")
    finally:
        plt.close("all")
   

    print("\nOpening saved visualizations automatically...")

    plot_files = [
        OUTPUT_DIR / "m1_cluster_selection.png",
        OUTPUT_DIR / "m1_clusters_pca.png",
        OUTPUT_DIR / "m1_cluster_behaviour_profile.png"
    ]

    for plot_file in plot_files:
        if plot_file.exists():
            print(f"Opening: {plot_file.name}")

            if platform.system() == "Windows":
                os.startfile(str(plot_file))
            else:
                print(f"Please open this file manually: {plot_file}")
        else:
            print(f"WARNING: Chart not found: {plot_file.name}")

    print("\nAll available charts have been opened.") 

    print("\nCOMPLETED: Customer segmentation finished. Review the cautions above before presenting results.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("\nMODEL 1 FAILED")
        print(f"Reason: {type(exc).__name__}: {exc}")
        print("Check the dataset filename, required columns, and installed packages.")
        raise
