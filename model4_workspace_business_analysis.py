
from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================================
# MODEL 4: WORKSPACE UTILIZATION, FACILITY DEMAND & COST
# Descriptive analysis and transparent business rules only
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "model4_analysis_output"
OUTPUT_DIR.mkdir(exist_ok=True)

FILES = {
    "utilization": "4_workspace_utilization_dataset.csv",
    "customer_usage": "customer_workspace_usage.csv",
    "facility_usage": "facility_usage_log.csv",
    "inventory": "facility_inventory_maintenance.csv",
    "feedback": "customer_feedback.csv",
}


def find_col(df, *names):
    """Find a column without depending on capitalization."""
    lookup = {
        str(c).strip().lower().replace(" ", "_"): c
        for c in df.columns
    }

    for name in names:
        key = name.strip().lower().replace(" ", "_")
        if key in lookup:
            return lookup[key]

    return None


def number(df, column):
    if column is None:
        return pd.Series(np.nan, index=df.index)

    return pd.to_numeric(df[column], errors="coerce")


def save(df, filename):
    df.to_csv(
        OUTPUT_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )


def load_datasets():
    datasets = {}

    for key, filename in FILES.items():
        path = BASE_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Missing CSV file: {path}"
            )

        datasets[key] = pd.read_csv(
            path, low_memory=False
        )

    return datasets


# ==========================================================
# 1. WORKSPACE OCCUPANCY ANALYSIS
# ==========================================================

def workspace_analysis(df):
    workspace_type = find_col(
        df, "workspace_type", "space_type"
    )
    occupied = find_col(
        df, "occupied_units", "occupied_capacity"
    )
    capacity = find_col(
        df, "total_capacity", "total_units", "capacity"
    )
    date = find_col(
        df, "date", "record_date", "usage_date"
    )
    hour = find_col(
        df, "hour", "booking_hour", "time_hour"
    )
    weekday = find_col(
        df, "weekday", "day_name", "booking_day"
    )

    if not all([workspace_type, occupied, capacity]):
        print("WARNING: Required occupancy columns missing.")
        return {}

    data = df.copy()

    data["_occupied"] = number(data, occupied)
    data["_capacity"] = number(data, capacity)

    # Avoid negative unoccupied counts from invalid records.
    data["_unoccupied"] = (
        data["_capacity"] - data["_occupied"]
    )

    data.loc[
        (data["_unoccupied"] < 0)
        | (data["_occupied"] < 0)
        | (data["_capacity"] <= 0),
        ["_unoccupied"]
    ] = np.nan

    data["_rate"] = (
        data["_occupied"]
        / data["_capacity"].where(data["_capacity"] > 0)
    )

    # Use the supplied rate where available.
    supplied_rate = find_col(
        data, "utilization_rate", "occupancy_rate"
    )
    if supplied_rate:
        supplied = number(data, supplied_rate)
        data["_rate"] = supplied.where(
            supplied.between(0, 1),
            data["_rate"]
        )

    if date:
        data["_date"] = pd.to_datetime(
            data[date], errors="coerce"
        )
    else:
        data["_date"] = pd.NaT

    if hour:
        data["_hour"] = number(data, hour)
    else:
        data["_hour"] = data["_date"].dt.hour

    if weekday:
        data["_weekday"] = data[weekday].astype("string")
    else:
        data["_weekday"] = data["_date"].dt.day_name()

    # By workspace type
    by_type = data.groupby(
        workspace_type, dropna=False
    ).agg(
        records=("_occupied", "count"),
        mean_occupied_units=("_occupied", "mean"),
        mean_unoccupied_units=("_unoccupied", "mean"),
        mean_capacity=("_capacity", "mean"),
        mean_utilization_rate=("_rate", "mean")
    ).reset_index()

    by_type.rename(
        columns={workspace_type: "workspace_type"},
        inplace=True
    )
    by_type["mean_utilization_percent"] = (
        by_type["mean_utilization_rate"] * 100
    )

    save(by_type, "workspace_occupancy_by_type.csv")

    # By hour
    by_hour = data.groupby(
        "_hour", dropna=False
    ).agg(
        records=("_occupied", "count"),
        mean_occupied_units=("_occupied", "mean"),
        mean_unoccupied_units=("_unoccupied", "mean"),
        mean_utilization_rate=("_rate", "mean")
    ).reset_index()

    by_hour.rename(columns={"_hour": "hour"}, inplace=True)
    by_hour["mean_utilization_percent"] = (
        by_hour["mean_utilization_rate"] * 100
    )
    save(by_hour, "workspace_occupancy_by_hour.csv")

    # By weekday
    by_day = data.groupby(
        "_weekday", dropna=False
    ).agg(
        records=("_occupied", "count"),
        mean_occupied_units=("_occupied", "mean"),
        mean_unoccupied_units=("_unoccupied", "mean"),
        mean_utilization_rate=("_rate", "mean")
    ).reset_index()

    by_day.rename(
        columns={"_weekday": "weekday"}, inplace=True
    )
    by_day["mean_utilization_percent"] = (
        by_day["mean_utilization_rate"] * 100
    )
    save(by_day, "workspace_occupancy_by_weekday.csv")

    # By date and workspace type
    if data["_date"].notna().any():
        data["_date_only"] = data["_date"].dt.strftime(
            "%Y-%m-%d"
        )

        by_date = data.groupby(
            ["_date_only", workspace_type],
            dropna=False
        ).agg(
            records=("_occupied", "count"),
            mean_occupied_units=("_occupied", "mean"),
            mean_unoccupied_units=("_unoccupied", "mean"),
            mean_capacity=("_capacity", "mean"),
            mean_utilization_rate=("_rate", "mean")
        ).reset_index()

        by_date.rename(
            columns={
                "_date_only": "date",
                workspace_type: "workspace_type"
            },
            inplace=True
        )

        by_date["mean_utilization_percent"] = (
            by_date["mean_utilization_rate"] * 100
        )
    else:
        by_date = pd.DataFrame()

    save(by_date, "workspace_occupancy_by_date_type.csv")

    return {
        "type": by_type,
        "hour": by_hour,
        "weekday": by_day
    }


# ==========================================================
# 2. FACILITY USAGE AND ISSUE ANALYSIS
# ==========================================================

def facility_analysis(df):
    facility_id = find_col(
        df, "facility_id", "asset_id", "facility"
    )
    facility_name = find_col(
        df, "facility_name", "asset_name"
    )
    category = find_col(
        df, "facility_category", "category"
    )
    usage_count = find_col(
        df, "usage_count", "use_count", "number_of_uses"
    )
    duration = find_col(
        df, "usage_duration_minutes", "duration_minutes"
    )
    issue = find_col(
        df, "facility_issue_reported", "issue_reported"
    )
    issue_type = find_col(
        df, "facility_issue_type", "issue_type"
    )
    rating = find_col(
        df, "customer_satisfaction_rating",
        "customer_rating", "satisfaction_rating"
    )
    hour = find_col(
        df, "hour", "usage_hour", "booking_hour"
    )

    if not facility_id and not facility_name:
        print("WARNING: Facility identifier not found.")
        return pd.DataFrame()

    data = df.copy()

    key_col = facility_id or facility_name
    data["_facility_key"] = data[key_col].astype("string")
    data["_facility_name"] = (
        data[facility_name].astype("string")
        if facility_name else data["_facility_key"]
    )

    # Missing usage counts are not automatically interpreted
    # as zero usage.
    data["_uses"] = number(data, usage_count)
    if usage_count is None:
        data["_uses"] = 1.0

    data["_duration"] = number(data, duration)
    data["_rating"] = number(data, rating)

    if issue:
        data["_issue"] = (
            data[issue].astype("string")
            .str.strip().str.lower()
            .isin(["1", "true", "yes", "y", "reported", "issue"])
        )
    else:
        data["_issue"] = False

    result = data.groupby(
        ["_facility_key", "_facility_name"],
        dropna=False
    ).agg(
        recorded_rows=("_uses", "size"),
        recorded_usage_count=("_uses", "sum"),
        usage_duration_minutes=("_duration", "sum"),
        average_usage_duration_minutes=("_duration", "mean"),
        mean_customer_satisfaction=("_rating", "mean"),
        issue_rows=("_issue", "sum")
    ).reset_index()

    result["issue_rate_percent"] = (
        result["issue_rows"]
        / result["recorded_rows"].replace(0, np.nan)
        * 100
    )

    result["facility_category"] = "Unknown"

    if category:
        category_map = data.groupby(
            "_facility_key"
        )[category].agg(
            lambda s: (
                s.dropna().astype(str).mode().iloc[0]
                if not s.dropna().empty else "Unknown"
            )
        )
        result["facility_category"] = (
            result["_facility_key"].map(category_map)
        )

    # Relative bands only. They do not mean high or low
    # demand in an absolute business sense.
    ranks = result["recorded_usage_count"].rank(
        method="average", pct=True
    )

    result["relative_use_band"] = np.select(
        [ranks <= 1 / 3, ranks <= 2 / 3],
        [
            "Lower relative recorded use",
            "Middle relative recorded use"
        ],
        default="Higher relative recorded use"
    )

    result["interpretation_note"] = (
        "Recorded use only; not adjusted for availability, "
        "operating hours or essential service needs."
    )

    result.rename(
        columns={
            "_facility_key": "facility_id_or_key",
            "_facility_name": "facility_name"
        },
        inplace=True
    )

    save(
        result.sort_values(
            "recorded_usage_count", ascending=False
        ),
        "facility_usage_analysis.csv"
    )

    # Category-level summary
    if category:
        category_summary = data.groupby(
            category, dropna=False
        ).agg(
            recorded_rows=("_uses", "size"),
            recorded_usage_count=("_uses", "sum"),
            usage_duration_minutes=("_duration", "sum"),
            mean_customer_satisfaction=("_rating", "mean"),
            issue_rows=("_issue", "sum")
        ).reset_index()

        category_summary.rename(
            columns={category: "facility_category"},
            inplace=True
        )

        category_summary["issue_rate_percent"] = (
            category_summary["issue_rows"]
            / category_summary["recorded_rows"].replace(0, np.nan)
            * 100
        )
    else:
        category_summary = pd.DataFrame()

    save(category_summary, "facility_category_summary.csv")

    # Facility usage by hour
    if hour:
        by_hour = data.groupby(
            hour, dropna=False
        ).agg(
            recorded_rows=("_uses", "size"),
            recorded_usage_count=("_uses", "sum"),
            usage_duration_minutes=("_duration", "sum"),
            issue_rows=("_issue", "sum")
        ).reset_index()

        by_hour.rename(columns={hour: "hour"}, inplace=True)
    else:
        by_hour = pd.DataFrame(
            columns=["hour", "recorded_rows",
                     "recorded_usage_count"]
        )

    save(by_hour, "facility_usage_by_hour.csv")

    # Issue types among rows flagged as issues
    if issue_type:
        issue_types = (
            data.loc[data["_issue"], issue_type]
            .fillna("Unspecified")
            .astype(str)
            .value_counts()
            .rename_axis("issue_type")
            .reset_index(name="issue_count")
        )
    else:
        issue_types = pd.DataFrame(
            columns=["issue_type", "issue_count"]
        )

    save(issue_types, "facility_issue_types.csv")
    return result


# ==========================================================
# 3. FEEDBACK ANALYSIS
# ==========================================================

def feedback_analysis(df):
    facility = find_col(
        df, "facility_name", "facility", "asset_name"
    )
    category = find_col(
        df, "feedback_category", "category", "feedback_type"
    )
    rating = find_col(
        df, "rating", "customer_rating", "satisfaction_rating"
    )
    sentiment = find_col(df, "sentiment", "sentiment_label")

    if not facility or not category:
        save(
            pd.DataFrame(columns=[
                "facility_name", "feedback_category",
                "feedback_count"
            ]),
            "feedback_by_facility_and_category.csv"
        )
        return

    grouped = df.groupby(
        [facility, category], dropna=False
    )

    result = grouped.size().rename(
        "feedback_count"
    ).reset_index()

    if rating:
        avg_rating = grouped[rating].mean().reset_index(
            name="mean_feedback_rating"
        )
        result = result.merge(
            avg_rating, on=[facility, category], how="left"
        )

    if sentiment:
        sentiment_mode = grouped[sentiment].agg(
            lambda s: (
                s.dropna().mode().iloc[0]
                if not s.dropna().empty else "Unknown"
            )
        ).reset_index(name="most_common_sentiment")

        result = result.merge(
            sentiment_mode,
            on=[facility, category],
            how="left"
        )

    result.rename(
        columns={
            facility: "facility_name",
            category: "feedback_category"
        },
        inplace=True
    )

    save(result, "feedback_by_facility_and_category.csv")


# ==========================================================
# 4. INVENTORY AND MAINTENANCE RULES
# ==========================================================

def inventory_analysis(df):
    facility_id = find_col(
        df, "facility_id", "asset_id", "facility"
    )
    facility_name = find_col(
        df, "facility_name", "asset_name"
    )
    date = find_col(
        df, "snapshot_date", "record_date", "date",
        "maintenance_date"
    )
    stock = find_col(
        df, "stock_quantity", "stock_qty", "quantity_in_stock"
    )
    minimum = find_col(
        df, "minimum_stock_level", "min_stock_level",
        "minimum_quantity"
    )
    demand = find_col(
        df, "avg_daily_demand_30d", "avg_daily_demand"
    )
    total = find_col(
        df, "total_quantity", "total_qty", "quantity"
    )
    working = find_col(
        df, "working_quantity", "working_qty"
    )
    unavailable = find_col(
        df, "unavailable_quantity", "damaged_quantity",
        "out_of_service_quantity"
    )
    unit_cost = find_col(
        df, "unit_replacement_cost_inr",
        "unit_replacement_cost", "replacement_cost_per_unit"
    )
    condition = find_col(df, "condition_status", "condition")
    maintenance = find_col(
        df, "maintenance_status", "maintenance_state"
    )
    action = find_col(
        df, "recommended_action", "suggested_action"
    )

    if not facility_id and not facility_name:
        print("WARNING: Inventory facility identifier missing.")
        return pd.DataFrame()

    data = df.copy()
    key = facility_id or facility_name
    data["_key"] = data[key].astype("string")
    data["_date"] = (
        pd.to_datetime(data[date], errors="coerce")
        if date else pd.NaT
    )

    # Select latest dated snapshot per facility.
    data = data.sort_values("_date", na_position="first")
    latest = data.drop_duplicates("_key", keep="last").copy()

    for new, source in [
        ("_stock", stock),
        ("_minimum", minimum),
        ("_demand", demand),
        ("_total", total),
        ("_working", working),
        ("_unavailable", unavailable),
        ("_unit_cost", unit_cost),
    ]:
        latest[new] = number(latest, source)

    if unavailable is None and total and working:
        latest["_unavailable"] = (
            latest["_total"] - latest["_working"]
        )

    missing_stock = (
        latest["_stock"].isna()
        | latest["_minimum"].isna()
    )

    latest["inventory_decision"] = np.select(
        [
            missing_stock,
            latest["_stock"] < latest["_minimum"],
            latest["_stock"] == latest["_minimum"]
        ],
        [
            "Needs review - stock/minimum missing",
            "Review restock - below minimum",
            "At minimum - review replenishment"
        ],
        default="Stock at/above minimum - monitor"
    )

    latest["demand_data_status"] = np.where(
        latest["_demand"].isna(),
        "Demand missing - no demand-based order quantity",
        "Demand recorded - verify units and lead time"
    )

    latest["maintenance_decision"] = "Routine review"

    if condition:
        cond = latest[condition].astype("string").str.lower()
        urgent_condition = cond.str.contains(
            "critical|damaged|broken|poor|out.of.order|not working",
            na=False
        )
        latest.loc[
            urgent_condition, "maintenance_decision"
        ] = "Prioritize inspection/maintenance review"

    if maintenance:
        status = latest[maintenance].astype("string").str.lower()
        pending = status.str.contains(
            "overdue|pending|urgent|failed|unavailable",
            na=False
        )
        latest.loc[
            pending, "maintenance_decision"
        ] = "Review maintenance status and confirm priority"

    latest["estimated_replacement_cost_inr"] = (
        latest["_unavailable"] * latest["_unit_cost"]
    )

    latest.loc[
        latest["_unavailable"].isna()
        | latest["_unit_cost"].isna(),
        "estimated_replacement_cost_inr"
    ] = np.nan

    latest["cost_data_status"] = np.where(
        latest["_unit_cost"].isna(),
        "Replacement cost missing",
        "Rough estimate only - verify quantity and price"
    )

    keep = [
        c for c in [facility_id, facility_name] if c
    ]

    result = latest[keep + [
        "_date", "_stock", "_minimum", "_demand",
        "_total", "_working", "_unavailable",
        "inventory_decision", "demand_data_status",
        "maintenance_decision", "_unit_cost",
        "estimated_replacement_cost_inr", "cost_data_status"
    ]].copy()

    result.rename(
        columns={
            "_date": "latest_snapshot_date",
            "_stock": "stock_quantity",
            "_minimum": "minimum_stock_level",
            "_demand": "avg_daily_demand_30d",
            "_total": "total_quantity",
            "_working": "working_quantity",
            "_unavailable": "unavailable_quantity",
            "_unit_cost": "unit_replacement_cost_inr"
        },
        inplace=True
    )

    if action:
        # Kept for comparison only, not treated as ground truth.
        result["source_recommended_action_reference_only"] = (
            latest[action].values
        )

    save(result, "inventory_decisions_latest_snapshot.csv")
    return result


# ==========================================================
# 5. MANAGEMENT RECOMMENDATIONS
# ==========================================================

def recommendation_analysis(facility, inventory, workspace):
    recommendations = []

    def add(priority, area, evidence, action, limitation):
        recommendations.append({
            "priority": priority,
            "area": area,
            "recorded_evidence": evidence,
            "recommended_action": action,
            "limitation": limitation
        })

    if not facility.empty:
        for _, row in facility.iterrows():
            name = row.get("facility_name", "Facility")

            if row.get("relative_use_band") == "Lower relative recorded use":
                add(
                    "Review", "Facility demand",
                    f"{name}: lower relative recorded use.",
                    "Review visibility, operating hours, suitability and feedback before changing capacity.",
                    "Low recorded use does not prove low demand; availability and essential needs are not adjusted."
                )

            issue_rate = row.get("issue_rate_percent", np.nan)
            if pd.notna(issue_rate) and issue_rate >= 10:
                add(
                    "High", "Facility reliability",
                    f"{name}: {issue_rate:.1f}% of logged rows flagged as issues.",
                    "Inspect issue types and verify repair history; prioritize safety-related issues.",
                    "10% is a review trigger, not a validated service-level target."
                )

            rating = row.get("mean_customer_satisfaction", np.nan)
            if pd.notna(rating) and rating < 3:
                add(
                    "Review", "Customer experience",
                    f"{name}: mean recorded satisfaction {rating:.2f}.",
                    "Review feedback and investigate recurring complaints.",
                    "Confirm rating scale and sample size before comparing facilities."
                )

    if not inventory.empty:
        for _, row in inventory.iterrows():
            name = (
                row.get("facility_name")
                if "facility_name" in inventory.columns
                else row.get("facility_id", "Facility")
            )
            decision = str(row.get("inventory_decision", ""))

            if "below minimum" in decision.lower():
                add(
                    "High", "Inventory",
                    f"{name}: stock below supplied minimum.",
                    "Verify physical stock and supplier lead time, then apply the approved replenishment policy.",
                    "No order quantity is inferred without a validated demand/lead-time policy."
                )
            elif "needs review" in decision.lower():
                add(
                    "Review", "Inventory",
                    f"{name}: stock or minimum level is missing.",
                    "Update stock and minimum-level records before deciding whether to restock.",
                    "Missing values are not interpreted as zero."
                )

            maintenance = str(row.get("maintenance_decision", ""))
            if "prioritize" in maintenance.lower() or "review maintenance" in maintenance.lower():
                add(
                    "High", "Maintenance",
                    f"{name}: {maintenance}.",
                    "Confirm condition and prioritize based on safety and downtime impact.",
                    "Verify status against current operational records."
                )

    if workspace and not workspace["type"].empty:
        summary = workspace["type"].dropna(
            subset=["mean_utilization_rate"]
        )
        if not summary.empty:
            low = summary.sort_values(
                "mean_utilization_rate"
            ).iloc[0]
            high = summary.sort_values(
                "mean_utilization_rate"
            ).iloc[-1]

            add(
                "Review", "Workspace capacity",
                f"Lowest mean historical utilization: {low['workspace_type']} "
                f"({low['mean_utilization_rate'] * 100:.1f}%); "
                f"highest: {high['workspace_type']} "
                f"({high['mean_utilization_rate'] * 100:.1f}%).",
                "Compare peak-hour demand, availability, cost and customer needs before reallocating capacity.",
                "Historical averages are not live occupancy and do not prove capacity should be removed."
            )

    if not recommendations:
        add(
            "Review", "Data readiness",
            "No rule generated an action from available fields.",
            "Review source column names and update usage, inventory and maintenance records.",
            "Do not claim savings or business improvements without outcome evidence."
        )

    save(
        pd.DataFrame(recommendations),
        "management_recommendations.csv"
    )


# ==========================================================
# 6. OPTIONAL CHARTS AND FINAL REPORT
# ==========================================================

def create_charts(workspace):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return ["Charts skipped: install matplotlib with pip."]

    notes = []

    if workspace and not workspace["type"].empty:
        data = workspace["type"].dropna(
            subset=["mean_utilization_percent"]
        ).sort_values("mean_utilization_percent")

        if not data.empty:
            plt.figure(figsize=(9, 5))
            plt.barh(
                data["workspace_type"].astype(str),
                data["mean_utilization_percent"]
            )
            plt.xlabel("Mean historical utilization (%)")
            plt.title("Workspace Utilization by Type")
            plt.tight_layout()
            plt.savefig(
                OUTPUT_DIR / "chart_utilization_by_workspace_type.png",
                dpi=150
            )
            plt.close()
            notes.append("chart_utilization_by_workspace_type.png")

    if workspace and not workspace["hour"].empty:
        data = workspace["hour"].dropna(
            subset=["hour"]
        ).sort_values("hour")

        if not data.empty:
            plt.figure(figsize=(9, 5))
            plt.plot(
                data["hour"],
                data["mean_utilization_percent"],
                marker="o"
            )
            plt.xlabel("Hour")
            plt.ylabel("Mean utilization (%)")
            plt.title("Historical Utilization by Hour")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(
                OUTPUT_DIR / "chart_utilization_by_hour.png",
                dpi=150
            )
            plt.close()
            notes.append("chart_utilization_by_hour.png")

    return notes


def create_report(datasets, checks, chart_notes):
    lines = [
        "# Model 4 - Workspace Utilization, Facility Demand & Cost Analysis",
        "",
        "## Purpose",
        "Descriptive and transparent rule-based analysis. No ML model is trained.",
        "Source CSVs are not modified.",
        "",
        "## Data provenance",
        "- Explicitly Synthetic datasets are demonstration data.",
        "- Utilization dataset provenance is not established by this script.",
        "- Results describe supplied records; they do not prove causes or guarantee profit.",
        "",
        "## Dataset sizes"
    ]

    for key, df in datasets.items():
        lines.append(
            f"- {key}: {len(df)} rows x {len(df.columns)} columns"
        )

    lines += [
        "",
        "## Interpretation cautions",
        "- Facility usage bands are relative ranks, not absolute demand thresholds.",
        "- Usage is not adjusted for availability or essential service needs.",
        "- Occupancy is historical, not live.",
        "- Missing stock, demand and cost values are not invented.",
        "- Supplied recommended_action is not treated as ground truth.",
        "- Replacement estimates are scenarios, not confirmed savings.",
        "- Feedback-name matching is exploratory and not causal evidence.",
        "",
        "## Output files"
    ]

    for file in sorted(OUTPUT_DIR.iterdir()):
        if file.is_file() and file.name != "model4_analysis_report.md":
            lines.append(f"- {file.name}")

    lines += [
        "",
        "## Checks",
        "| Area | Check | Status | Details |",
        "|---|---|---|---|"
    ]

    for check in checks:
        details = str(check["details"]).replace("|", "\\|")
        lines.append(
            f"| {check['area']} | {check['check']} | "
            f"{check['status']} | {details} |"
        )

    lines += ["", "## Charts"]
    lines += [f"- {note}" for note in chart_notes]

    (OUTPUT_DIR / "model4_analysis_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main():
    datasets = load_datasets()
    checks = []

    for key, df in datasets.items():
        checks.append({
            "area": key,
            "check": "Data loaded",
            "status": "PASS",
            "details": f"{len(df)} rows, {len(df.columns)} columns"
        })

    workspace = workspace_analysis(datasets["utilization"])
    facility = facility_analysis(datasets["facility_usage"])
    feedback_analysis(datasets["feedback"])
    inventory = inventory_analysis(datasets["inventory"])

    recommendation_analysis(facility, inventory, workspace)
    charts = create_charts(workspace)

    save(pd.DataFrame(checks), "analysis_checks.csv")
    create_report(datasets, checks, charts)

    print("\nModel 4 analysis completed.")
    print("No ML model trained.")
    print("Original CSV files were not modified.")
    print(f"Output folder: {OUTPUT_DIR}")
    print("Open model4_analysis_report.md first.")


if __name__ == "__main__":
    main()
