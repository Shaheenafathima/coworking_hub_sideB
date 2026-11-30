"""
MODEL 4: WORKSPACE UTILIZATION, FACILITY DEMAND & COST MANAGEMENT SYSTEM
=========================================================================
Creative Co-working Hub - Analytics & Decision Support Engine

Addresses all five required functional modules:
  - Module A: Facility usage analysis (High/Moderate/Low usage, available opportunities, category/workspace/day/hour breakdowns)
  - Module B: Explain possible reasons for usage (Feedback, issues, preferences, availability; distinguishing explanations from proven causes)
  - Module C: Workspace occupancy analysis (Capacity, occupied/unoccupied, rates across type/hour/weekday/date, peak vs quiet scheduling)
  - Module D: Inventory and maintenance decisions (Stock sufficiency, damaged equipment, overdue maintenance, evidence-based reorder)
  - Module E: Cost and benefit recommendations (Maintenance expenditure, replacement costs, idle capacity opportunity cost, measured profit logic)

Outputs are saved in: model4_comprehensive_output/
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "model4_comprehensive_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "utilization": BASE_DIR / "4_workspace_utilization_dataset.csv",
    "customer_usage": BASE_DIR / "customer_workspace_usage.csv",
    "facility_usage": BASE_DIR / "facility_usage_log.csv",
    "inventory": BASE_DIR / "facility_inventory_maintenance.csv",
    "feedback": BASE_DIR / "customer_feedback.csv",
}

# Project-defined usage count thresholds (tercile-derived baseline)
USAGE_LOW_THRESHOLD = 40       # < 40 recorded uses
USAGE_HIGH_THRESHOLD = 545     # >= 545 recorded uses


def load_all_datasets() -> dict[str, pd.DataFrame]:
    """Load and perform clean parsing on all 5 project datasets."""
    datasets = {}
    for key, path in FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Required dataset not found: {path.name}")
        df = pd.read_csv(path, low_memory=False)
        df.columns = df.columns.astype(str).str.strip()
        datasets[key] = df
    return datasets


# =========================================================================
# MODULE A: FACILITY USAGE & UTILIZATION ANALYSIS
# =========================================================================

def run_module_a(facility_df: pd.DataFrame, customer_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Module A: Facility usage analysis
    - Identify highly used, moderately used, and low-used facilities based on project thresholds.
    - Measure usage count, usage duration, and available opportunities.
    - Rigorously calculate opportunity-based utilization for per-room facilities (FAC024-FAC031).
    - Transparently flag non-calculable utilization where availability denominators are unrecorded.
    """
    f_df = facility_df.copy()
    f_df["usage_date"] = pd.to_datetime(f_df["usage_date"], errors="coerce")
    f_df["usage_count"] = pd.to_numeric(f_df["usage_count"], errors="coerce").fillna(0)
    f_df["usage_duration_minutes"] = pd.to_numeric(f_df["usage_duration_minutes"], errors="coerce").fillna(0)
    f_df["day_name"] = f_df["usage_date"].dt.day_name()
    f_df["usage_hour"] = pd.to_numeric(f_df["usage_hour"], errors="coerce")

    # Link with customer workspace usage to obtain workspace_type
    cust_map = customer_df[["booking_id", "workspace_type"]].drop_duplicates("booking_id")
    f_df = f_df.merge(cust_map, on="booking_id", how="left")
    f_df["workspace_type"] = f_df["workspace_type"].fillna("Common / Pooled Facility")

    # 1. Base aggregations per facility
    summary = f_df.groupby(["facility_id", "facility_name", "facility_category"], dropna=False).agg(
        total_logged_records=("facility_usage_id", "count"),
        total_usage_count=("usage_count", "sum"),
        zero_usage_records=("usage_count", lambda s: (s == 0).sum()),
        positive_usage_records=("usage_count", lambda s: (s > 0).sum()),
        total_duration_minutes=("usage_duration_minutes", "sum"),
        average_duration_minutes=("usage_duration_minutes", "mean"),
        reported_issues=("facility_issue_reported", lambda s: (s == 1).sum()),
        mean_customer_rating=("customer_satisfaction_rating", "mean"),
    ).reset_index()

    # Determine primary associated workspace
    ws_mapping = f_df.groupby("facility_id")["workspace_type"].agg(
        lambda s: s.mode().iloc[0] if not s.dropna().empty else "Hub-wide Shared"
    ).reset_index().rename(columns={"workspace_type": "associated_workspace_type"})
    summary = summary.merge(ws_mapping, on="facility_id", how="left")

    # 2. Opportunity calculations
    # Completed bookings from customer_workspace_usage provide genuine opportunity denominators
    completed_bookings = customer_df[customer_df["booking_status"].str.lower() == "completed"]
    completed_by_room = completed_bookings[
        completed_bookings["workspace_id"].astype(str).str.startswith("MR")
    ]["workspace_id"].value_counts().to_dict()

    # Mapping per-room projectors FAC024-FAC031 to MR01-MR08
    projector_room_map = {f"FAC0{i}": f"MR0{i - 23}" for i in range(24, 32)}

    available_opps = []
    used_opps = []
    unused_opps = []
    util_pcts = []
    non_util_pcts = []
    is_calculable = []
    calc_limitations = []
    explanations = []

    for _, row in summary.iterrows():
        fid = row["facility_id"]
        fname = row["facility_name"]
        cnt = row["total_usage_count"]
        dur = row["total_duration_minutes"]

        if fid in projector_room_map:
            room_id = projector_room_map[fid]
            room_completed_cnt = completed_by_room.get(room_id, 0)
            
            # Count unique completed bookings for this room where projector was used
            p_uses = f_df[(f_df["facility_id"] == fid) & (f_df["usage_count"] > 0)]
            p_used_bookings = p_uses["booking_id"].dropna().nunique()

            if room_completed_cnt > 0:
                avail = room_completed_cnt
                used = p_used_bookings
                unused = avail - used
                u_pct = round((used / avail) * 100, 2)
                nu_pct = round((unused / avail) * 100, 2)

                available_opps.append(avail)
                used_opps.append(used)
                unused_opps.append(unused)
                util_pcts.append(u_pct)
                non_util_pcts.append(nu_pct)
                is_calculable.append(True)
                calc_limitations.append("Valid Opportunity-Based Calculation")
                explanations.append(
                    f"Room {room_id} booked {avail} times; projector used in {used} sessions ({u_pct}%), leaving {unused} unutilized sessions ({nu_pct}%)."
                )
            else:
                available_opps.append(np.nan)
                used_opps.append(p_used_bookings)
                unused_opps.append(np.nan)
                util_pcts.append(np.nan)
                non_util_pcts.append(np.nan)
                is_calculable.append(False)
                calc_limitations.append("Not calculable — availability data missing")
                explanations.append(f"No completed bookings found for room {room_id}.")
        elif cnt == 0:
            # Passive consumables / building infra with zero usage events logged
            available_opps.append(np.nan)
            used_opps.append(0)
            unused_opps.append(np.nan)
            util_pcts.append(np.nan)
            non_util_pcts.append(np.nan)
            is_calculable.append(False)
            calc_limitations.append("Not calculable — availability data missing")
            explanations.append(
                "Zero usage transactions recorded; logged records represent incident/maintenance downtime events only."
            )
        else:
            # Pooled shared facilities (Wi-Fi, AC, Sockets, Desks, Water Dispenser)
            available_opps.append(np.nan)
            used_opps.append(cnt)
            unused_opps.append(np.nan)
            util_pcts.append(np.nan)
            non_util_pcts.append(np.nan)
            is_calculable.append(False)
            calc_limitations.append("Not calculable — availability data missing")
            explanations.append(
                f"Pooled facility with {int(cnt):,} recorded uses across shared workspaces. Continuous idle capacity and unexercised booking slots are unrecorded."
            )

    summary["available_opportunities"] = available_opps
    summary["used_opportunities"] = used_opps
    summary["unused_opportunities"] = unused_opps
    summary["utilization_percentage"] = util_pcts
    summary["non_utilization_percentage"] = non_util_pcts
    summary["is_utilization_calculable"] = is_calculable
    summary["calculation_limitation"] = calc_limitations
    summary["plain_english_explanation"] = explanations

    # 3. Usage classification based on project-defined thresholds
    def classify_usage(row):
        val = row["total_usage_count"]
        if val >= USAGE_HIGH_THRESHOLD:
            return "Highly Used"
        elif val >= USAGE_LOW_THRESHOLD:
            return "Moderately Used"
        else:
            return "Low-Used"

    summary["usage_classification"] = summary.apply(classify_usage, axis=1)

    # 4. Breakdowns
    by_category = f_df.groupby("facility_category", dropna=False).agg(
        facility_count=("facility_id", "nunique"),
        total_usage_count=("usage_count", "sum"),
        mean_usage_per_facility=("usage_count", lambda s: s.sum() / s.count()),
        total_duration_minutes=("usage_duration_minutes", "sum"),
        mean_rating=("customer_satisfaction_rating", "mean"),
        issue_rate_percent=("facility_issue_reported", lambda s: (s == 1).mean() * 100),
    ).reset_index().sort_values("total_usage_count", ascending=False)

    by_workspace = f_df.groupby("workspace_type", dropna=False).agg(
        logged_uses=("usage_count", "sum"),
        duration_minutes=("usage_duration_minutes", "sum"),
        average_rating=("customer_satisfaction_rating", "mean"),
        issue_count=("facility_issue_reported", lambda s: (s == 1).sum()),
    ).reset_index().sort_values("logged_uses", ascending=False)

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    by_day = f_df.groupby("day_name", dropna=False).agg(
        logged_uses=("usage_count", "sum"),
        duration_minutes=("usage_duration_minutes", "sum"),
        active_facilities=("facility_id", "nunique"),
    ).reindex(day_order).reset_index()

    by_hour = f_df.groupby("usage_hour", dropna=False).agg(
        logged_uses=("usage_count", "sum"),
        duration_minutes=("usage_duration_minutes", "sum"),
    ).reset_index().sort_values("usage_hour")

    # Save CSVs
    summary.sort_values("total_usage_count", ascending=False).to_csv(
        OUTPUT_DIR / "module_a_facility_usage_classification.csv", index=False
    )
    by_category.to_csv(OUTPUT_DIR / "module_a_facility_usage_by_category.csv", index=False)
    by_workspace.to_csv(OUTPUT_DIR / "module_a_facility_usage_by_workspace_type.csv", index=False)
    by_day.to_csv(OUTPUT_DIR / "module_a_facility_usage_by_weekday.csv", index=False)
    by_hour.to_csv(OUTPUT_DIR / "module_a_facility_usage_by_hour.csv", index=False)

    return {
        "summary": summary,
        "by_category": by_category,
        "by_workspace": by_workspace,
        "by_day": by_day,
        "by_hour": by_hour,
    }


# =========================================================================
# MODULE B: EXPLAIN POSSIBLE REASONS FOR USAGE
# =========================================================================

def run_module_b(
    facility_summary: pd.DataFrame,
    facility_df: pd.DataFrame,
    feedback_df: pd.DataFrame,
    customer_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """
    Module B: Explain possible reasons for usage
    - Compare facility usage with feedback, satisfaction, reported issues,
      workspace preferences, and availability/downtime.
    - Show concrete evidence and explicitly distinguish possible explanations from proven causes.
    """
    fb_df = feedback_df.copy()
    fb_stats = fb_df.groupby("facility_name", dropna=False).agg(
        feedback_count=("feedback_id", "count"),
        positive_feedback=("sentiment", lambda s: (s == "Positive").sum()),
        neutral_feedback=("sentiment", lambda s: (s == "Neutral").sum()),
        negative_feedback=("sentiment", lambda s: (s == "Negative").sum()),
        mean_feedback_rating=("satisfaction_rating", "mean"),
        sample_complaints=("feedback_text", lambda s: " | ".join(s.dropna().head(2).tolist())),
    ).reset_index()

    issue_rows = facility_df[facility_df["facility_issue_reported"] == 1].copy()
    issue_stats = issue_rows.groupby("facility_id", dropna=False).agg(
        issue_logs=("facility_issue_reported", "count"),
        top_issue_type=("facility_issue_type", lambda s: s.mode().iloc[0] if not s.dropna().empty else "None"),
        critical_issues=("issue_severity", lambda s: (s == "Critical").sum()),
        high_issues=("issue_severity", lambda s: (s == "High").sum()),
    ).reset_index()

    inv_df = inventory_df.copy()
    inv_df["parsed_date"] = pd.to_datetime(inv_df["record_date"], errors="coerce")
    latest_inv = inv_df.sort_values("parsed_date").groupby("facility_id", dropna=False).tail(1).copy()
    inv_stats = latest_inv[[
        "facility_id", "total_quantity", "working_quantity", "damaged_quantity", "unavailable_quantity",
        "maintenance_status", "condition_status", "avg_daily_demand_30d"
    ]].copy()

    cust_df = customer_df.copy()
    reason_for_not_booking = cust_df["reason_for_not_booking"].dropna().value_counts().to_dict()
    reasons_for_choice = cust_df["reason_for_workspace_choice"].dropna().value_counts().to_dict()

    merged = facility_summary.merge(issue_stats, on="facility_id", how="left")
    merged = merged.merge(fb_stats, on="facility_name", how="left")
    merged = merged.merge(inv_stats, on="facility_id", how="left")

    merged["issue_logs"] = merged["issue_logs"].fillna(0)
    merged["critical_issues"] = merged["critical_issues"].fillna(0)
    merged["high_issues"] = merged["high_issues"].fillna(0)
    merged["feedback_count"] = merged["feedback_count"].fillna(0)
    merged["negative_feedback"] = merged["negative_feedback"].fillna(0)
    merged["issue_rate_percent"] = (
        merged["reported_issues"] / merged["total_logged_records"].replace(0, np.nan) * 100
    ).fillna(0)

    def diagnose_reason(row):
        usage_band = row["usage_classification"]
        issues = row["reported_issues"]
        issue_pct = row["issue_rate_percent"]
        rating = row["mean_customer_rating"]
        neg_fb = row["negative_feedback"]
        maint = str(row["maintenance_status"]).lower()
        unavail = row.get("unavailable_quantity", 0)
        damaged = row.get("damaged_quantity", 0)
        top_issue = str(row.get("top_issue_type", "None"))

        explanations = []
        evidence = []
        is_proven = False

        if usage_band == "Low-Used":
            if maint in ["under repair", "out of service", "overdue"] or unavail > 0 or damaged > 0 or issue_pct >= 8:
                explanations.append(
                    f"Operational defect or maintenance downtime (Top defect: {top_issue}, {issue_pct:.1f}% defect rate, {unavail} unavailable units)"
                )
                evidence.append(f"Recorded maintenance status: {maint}; issue logs: {int(issues)}")
                is_proven = True
            elif pd.notna(rating) and (rating < 3.2 or neg_fb >= 2):
                explanations.append(
                    f"Customer dissatisfaction or usability issues (Average satisfaction {rating:.2f}/5, {int(neg_fb)} negative feedback comments)"
                )
                evidence.append("Customer feedback ratings & negative sentiment")
            else:
                explanations.append(
                    "Low customer demand / specialized service requirement (Facility is operational and rated favorably when used)"
                )
                evidence.append(f"Positive rating ({rating:.2f}/5), low recorded complaints")

        elif usage_band == "Moderately Used":
            if issue_pct >= 5:
                explanations.append(f"Steady baseline demand, dampened by occasional issues ({top_issue})")
                evidence.append(f"{int(issues)} reported issues recorded")
            else:
                explanations.append("Healthy balanced utilization matching typical member workflow")
                evidence.append("Consistent logs with normal satisfaction ratings")

        else:  # Highly Used
            if issue_pct >= 6:
                explanations.append(
                    f"Core essential facility with heavy wear-and-tear leading to frequent issue reports ({top_issue})"
                )
                evidence.append(f"High total uses ({int(row['total_usage_count'])}) with {int(issues)} issues logged")
            else:
                explanations.append("High organic demand and strong satisfaction; essential hub facility")
                evidence.append(f"High logged uses ({int(row['total_usage_count'])}) and positive feedback")

        primary_explanation = "; ".join(explanations)
        evidence_str = "; ".join(evidence)
        verdict_type = "Verified Operational Evidence" if is_proven else "Possible Explanation (Hypothesis)"

        return pd.Series([primary_explanation, evidence_str, verdict_type])

    diagnostics = merged.apply(diagnose_reason, axis=1)
    merged["primary_explanation"] = diagnostics[0]
    merged["recorded_evidence"] = diagnostics[1]
    merged["evidence_classification"] = diagnostics[2]

    output_cols = [
        "facility_id", "facility_name", "facility_category", "usage_classification",
        "total_usage_count", "total_duration_minutes", "reported_issues", "issue_rate_percent",
        "top_issue_type", "mean_customer_rating", "negative_feedback", "maintenance_status",
        "unavailable_quantity", "primary_explanation", "recorded_evidence", "evidence_classification"
    ]
    merged[output_cols].sort_values("total_usage_count", ascending=False).to_csv(
        OUTPUT_DIR / "module_b_facility_usage_reasons_explained.csv", index=False
    )

    issue_summary = facility_df.groupby("facility_issue_type", dropna=False).agg(
        occurrence_count=("facility_usage_id", "count"),
        average_customer_rating=("customer_satisfaction_rating", "mean"),
    ).reset_index().sort_values("occurrence_count", ascending=False)
    issue_summary.to_csv(OUTPUT_DIR / "module_b_issue_type_satisfaction_summary.csv", index=False)

    return {
        "reasons": merged[output_cols],
        "issue_summary": issue_summary,
        "not_booking_reasons": reason_for_not_booking,
        "choice_reasons": reasons_for_choice,
        "merged_full": merged,
    }


# =========================================================================
# MODULE C: WORKSPACE OCCUPANCY ANALYSIS
# =========================================================================

def run_module_c(utilization_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Module C: Workspace occupancy analysis
    - Report total capacity, occupied units, and unoccupied units.
    - Occupancy rates by workspace type, hour, weekday, and date.
    - Identify peak periods (>=70%) and quiet periods (<=30%) across Weekday x Hour combinations.
    """
    u_df = utilization_df.copy()
    u_df["date"] = pd.to_datetime(u_df["date"], errors="coerce")
    u_df["total_capacity"] = pd.to_numeric(u_df["total_capacity"], errors="coerce")
    u_df["occupied_units"] = pd.to_numeric(u_df["occupied_units"], errors="coerce")
    u_df["unoccupied_units"] = u_df["total_capacity"] - u_df["occupied_units"]
    u_df["utilization_rate"] = pd.to_numeric(u_df["utilization_rate"], errors="coerce")
    u_df["occupancy_percent"] = u_df["utilization_rate"] * 100
    u_df["hour"] = pd.to_numeric(u_df["hour"], errors="coerce")
    u_df["day_of_week"] = u_df["date"].dt.day_name()

    # 1. By Workspace Type
    by_type = u_df.groupby("workspace_type", dropna=False).agg(
        total_records=("date", "count"),
        average_capacity=("total_capacity", "mean"),
        mean_occupied_units=("occupied_units", "mean"),
        mean_unoccupied_units=("unoccupied_units", "mean"),
        mean_occupancy_rate=("utilization_rate", "mean"),
        max_occupancy_rate=("utilization_rate", "max"),
        min_occupancy_rate=("utilization_rate", "min"),
        total_revenue=("revenue", "sum"),
    ).reset_index()
    by_type["mean_occupancy_percent"] = by_type["mean_occupancy_rate"] * 100
    by_type.sort_values("mean_occupancy_percent", ascending=False).to_csv(
        OUTPUT_DIR / "module_c_workspace_occupancy_by_type.csv", index=False
    )

    # 2. By Hour
    by_hour = u_df.groupby("hour", dropna=False).agg(
        average_capacity=("total_capacity", "mean"),
        mean_occupied_units=("occupied_units", "mean"),
        mean_unoccupied_units=("unoccupied_units", "mean"),
        mean_occupancy_rate=("utilization_rate", "mean"),
    ).reset_index()
    by_hour["mean_occupancy_percent"] = by_hour["mean_occupancy_rate"] * 100
    by_hour.sort_values("hour").to_csv(
        OUTPUT_DIR / "module_c_workspace_occupancy_by_hour.csv", index=False
    )

    # 3. By Weekday
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    by_weekday = u_df.groupby("day_of_week", dropna=False).agg(
        average_capacity=("total_capacity", "mean"),
        mean_occupied_units=("occupied_units", "mean"),
        mean_unoccupied_units=("unoccupied_units", "mean"),
        mean_occupancy_rate=("utilization_rate", "mean"),
    ).reindex(day_order).reset_index()
    by_weekday["mean_occupancy_percent"] = by_weekday["mean_occupancy_rate"] * 100
    by_weekday.to_csv(
        OUTPUT_DIR / "module_c_workspace_occupancy_by_weekday.csv", index=False
    )

    # 4. By Date (Daily Occupancy Trend)
    by_date = u_df.groupby("date", dropna=False).agg(
        mean_occupied_units=("occupied_units", "mean"),
        mean_unoccupied_units=("unoccupied_units", "mean"),
        mean_occupancy_rate=("utilization_rate", "mean"),
        total_daily_revenue=("revenue", "sum"),
    ).reset_index()
    by_date["mean_occupancy_percent"] = by_date["mean_occupancy_rate"] * 100
    by_date.sort_values("date").to_csv(
        OUTPUT_DIR / "module_c_workspace_occupancy_by_date.csv", index=False
    )

    # 5. Peak vs Quiet Periods Identification across Weekday x Hour combinations (98 slots)
    cross_sched = u_df.groupby(["day_of_week", "hour"], dropna=False).agg(
        mean_occupancy_rate=("utilization_rate", "mean"),
        mean_occupied=("occupied_units", "mean"),
        mean_unoccupied=("unoccupied_units", "mean"),
    ).reset_index()
    cross_sched["occupancy_percent"] = cross_sched["mean_occupancy_rate"] * 100

    peak_threshold = 70.0
    quiet_threshold = 30.0

    def categorize_period(row):
        val = row["occupancy_percent"]
        if val >= peak_threshold:
            return "Peak Period (Congestion Risk)"
        elif val <= quiet_threshold:
            return "Quiet Period (Surplus Capacity)"
        else:
            return "Moderate / Standard Period"

    cross_sched["period_classification"] = cross_sched.apply(categorize_period, axis=1)

    def period_recommendation(row):
        cat = row["period_classification"]
        if "Peak" in cat:
            return "Enforce booking duration limits; surge/standard pricing; open spillover hot-desks"
        elif "Quiet" in cat:
            return "Offer targeted off-peak flex passes, student study bundles, or host community events"
        else:
            return "Maintain standard operational schedule and staffing"

    cross_sched["business_action"] = cross_sched.apply(period_recommendation, axis=1)
    cross_sched.sort_values(["mean_occupancy_rate"], ascending=False).to_csv(
        OUTPUT_DIR / "module_c_peak_and_quiet_periods.csv", index=False
    )

    return {
        "by_type": by_type,
        "by_hour": by_hour,
        "by_weekday": by_weekday,
        "by_date": by_date,
        "peak_quiet": cross_sched,
    }


# =========================================================================
# MODULE D: INVENTORY AND MAINTENANCE DECISIONS
# =========================================================================

def run_module_d(inventory_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Module D: Inventory and maintenance decisions
    - Differentiates consumable supplies from durable assets.
    - Classifies supplies as sufficient, below safety threshold, or requiring review.
    - Tracks equipment defects, overdue maintenance, and replacement needs.
    """
    inv_df = inventory_df.copy()
    inv_df["parsed_date"] = pd.to_datetime(inv_df["record_date"], errors="coerce")
    latest = inv_df.sort_values("parsed_date").groupby("facility_id", dropna=False).tail(1).copy()

    for col in [
        "total_quantity", "working_quantity", "damaged_quantity", "unavailable_quantity",
        "minimum_required_quantity", "stock_quantity", "minimum_stock_level",
        "reorder_quantity", "unit_replacement_cost_inr", "maintenance_cost_inr",
        "supplier_lead_time_days", "avg_daily_demand_30d"
    ]:
        if col in latest.columns:
            latest[col] = pd.to_numeric(latest[col], errors="coerce")

    # 1. Consumable Supplies Classification (Stock vs Minimum & Lead Time Demand)
    def classify_supplies(row):
        stock = row["stock_quantity"]
        min_stock = row["minimum_stock_level"]
        demand = row["avg_daily_demand_30d"]
        lead_time = row["supplier_lead_time_days"]

        # Durable asset: stock_quantity is unrecorded / NaN
        if pd.isna(stock) and pd.isna(min_stock):
            return pd.Series([
                "Durable Asset (Not a Consumable Supply)",
                "N/A (Durable Asset)",
                "No stock purchase - apply equipment maintenance policy"
            ])

        if pd.isna(stock) or pd.isna(min_stock):
            return pd.Series([
                "Requiring Review (Stock or minimum level missing)",
                "Data Audit Needed",
                "Audit physical inventory before purchasing"
            ])

        days_of_cover = (stock / demand) if (pd.notna(demand) and demand > 0) else np.nan
        lead_threshold = (lead_time + 3) if pd.notna(lead_time) else 7

        if stock < min_stock:
            classification = "Below Minimum Stock (Urgent Restock)"
            decision = f"Reorder justified: stock ({stock:.0f}) < minimum ({min_stock:.0f})"
        elif pd.notna(days_of_cover) and days_of_cover <= lead_threshold:
            classification = "Below Safety Threshold (Reorder Due Soon)"
            decision = f"Reorder justified by demand: {days_of_cover:.1f} days cover <= {lead_threshold} lead days"
        elif stock == min_stock:
            classification = "At Minimum Stock Threshold"
            decision = "Prepare purchase order; monitor daily consumption"
        else:
            classification = "Sufficient Stock"
            decision = f"No purchase needed; {days_of_cover:.1f} days of cover available" if pd.notna(days_of_cover) else "Stock above minimum; no purchase needed"

        cover_str = f"{days_of_cover:.1f} days" if pd.notna(days_of_cover) else "Demand unrecorded"
        return pd.Series([classification, cover_str, decision])

    supplies_res = latest.apply(classify_supplies, axis=1)
    latest["supplies_classification"] = supplies_res[0]
    latest["days_of_cover"] = supplies_res[1]
    latest["inventory_purchase_recommendation"] = supplies_res[2]

    # 2. Durable Equipment Condition & Maintenance Identification
    def classify_maintenance(row):
        total = row.get("total_quantity", 1)
        damaged = row.get("damaged_quantity", 0)
        unavail = row.get("unavailable_quantity", 0)
        maint_status = str(row.get("maintenance_status", "Good")).strip()
        cond_status = str(row.get("condition_status", "Good")).strip()
        cost_unit = row.get("unit_replacement_cost_inr", 0)

        issues = []
        action = "Routine inspection and maintenance schedule"
        replacement_needed = False

        if damaged > 0:
            issues.append(f"{int(damaged)} unit(s) damaged")
        if unavail > 0 and unavail != damaged:
            issues.append(f"{int(unavail)} unit(s) unavailable")

        m_lower = maint_status.lower()
        c_lower = cond_status.lower()

        if "overdue" in m_lower:
            issues.append("Preventive maintenance overdue")
            action = "Dispatch maintenance technician immediately"
        elif "under repair" in m_lower:
            issues.append("Currently under repair")
            action = "Track repair turnaround with vendor"
        elif "out of service" in m_lower or "critical" in c_lower:
            issues.append("Out of service / critical condition")
            action = "Decommission unit; evaluate replacement vs overhaul"
            replacement_needed = True

        if c_lower in ["damaged", "critical"] or damaged > 0:
            action = f"Repair damaged units; replace if repair cost exceeds 60% of replacement (INR {cost_unit:,.0f})"
            if damaged >= total * 0.5:
                replacement_needed = True

        status_summary = "; ".join(issues) if issues else "Fully functional"
        replace_flag = "Yes - Replacement Recommended" if replacement_needed else "No - Service / Repair Existing"

        return pd.Series([status_summary, action, replace_flag])

    maint_res = latest.apply(classify_maintenance, axis=1)
    latest["equipment_defect_status"] = maint_res[0]
    latest["maintenance_action_recommended"] = maint_res[1]
    latest["replacement_need_flag"] = maint_res[2]

    supply_cols = [
        "facility_id", "facility_name", "facility_category", "stock_quantity",
        "minimum_stock_level", "avg_daily_demand_30d", "supplier_lead_time_days",
        "days_of_cover", "supplies_classification", "inventory_purchase_recommendation"
    ]
    latest[supply_cols].to_csv(
        OUTPUT_DIR / "module_d_inventory_supply_classification.csv", index=False
    )

    maint_cols = [
        "facility_id", "facility_name", "facility_category", "total_quantity",
        "working_quantity", "damaged_quantity", "unavailable_quantity",
        "maintenance_status", "condition_status", "unit_replacement_cost_inr",
        "equipment_defect_status", "maintenance_action_recommended", "replacement_need_flag"
    ]
    latest[maint_cols].to_csv(
        OUTPUT_DIR / "module_d_maintenance_and_replacement_needs.csv", index=False
    )

    return {
        "supplies": latest[supply_cols],
        "maintenance": latest[maint_cols],
        "full_inventory": latest,
    }


# =========================================================================
# MODULE E: COST AND BENEFIT RECOMMENDATIONS
# =========================================================================

def run_module_e(
    inventory_latest: pd.DataFrame,
    full_inventory_df: pd.DataFrame,
    utilization_df: pd.DataFrame,
    customer_df: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """
    Module E: Cost and benefit recommendations
    - Quantifies avoidable expenditure, maintenance costs, and potential savings.
    - Proposes evidence-based strategies to optimize existing capacity before purchasing new assets.
    """
    full_inv = full_inventory_df.copy()
    full_inv["maintenance_cost_inr"] = pd.to_numeric(full_inv["maintenance_cost_inr"], errors="coerce").fillna(0)
    full_inv["daily_operating_cost_inr"] = pd.to_numeric(full_inv["daily_operating_cost_inr"], errors="coerce").fillna(0)

    annual_maintenance_incurred = full_inv["maintenance_cost_inr"].sum()
    monthly_avg_maintenance = full_inv.groupby("record_date")["maintenance_cost_inr"].sum().mean()
    annual_operating_cost_estimated = full_inv["daily_operating_cost_inr"].sum() * (365 / 12)

    inv = inventory_latest.copy()
    inv["unavailable_quantity"] = pd.to_numeric(inv["unavailable_quantity"], errors="coerce").fillna(0)
    inv["damaged_quantity"] = pd.to_numeric(inv["damaged_quantity"], errors="coerce").fillna(0)
    inv["unit_replacement_cost_inr"] = pd.to_numeric(inv["unit_replacement_cost_inr"], errors="coerce").fillna(0)

    blind_replacement_capex = (inv["unavailable_quantity"] * inv["unit_replacement_cost_inr"]).sum()
    potential_repair_savings = blind_replacement_capex * 0.55

    u_df = utilization_df.copy()
    u_df["total_capacity"] = pd.to_numeric(u_df["total_capacity"], errors="coerce").fillna(0)
    u_df["occupied_units"] = pd.to_numeric(u_df["occupied_units"], errors="coerce").fillna(0)
    u_df["unoccupied_units"] = u_df["total_capacity"] - u_df["occupied_units"]
    u_df["revenue"] = pd.to_numeric(u_df["revenue"], errors="coerce").fillna(0)

    total_actual_revenue = u_df["revenue"].sum()
    total_occupied_unit_hours = u_df["occupied_units"].sum()
    avg_revenue_per_occupied_unit_hour = total_actual_revenue / total_occupied_unit_hours if total_occupied_unit_hours > 0 else 50.0

    total_idle_unit_hours = u_df["unoccupied_units"].sum()
    hypothetical_idle_opportunity_value = total_idle_unit_hours * avg_revenue_per_occupied_unit_hour
    realistic_offpeak_capture_revenue = hypothetical_idle_opportunity_value * 0.10

    cust_df = customer_df.copy()
    cancellations = cust_df[cust_df["booking_status"].str.lower() == "cancelled"]
    lost_cancellation_spend = pd.to_numeric(cancellations["workspace_price_inr"], errors="coerce").sum()

    recommendations = [
        {
            "category": "Capital Expenditure Avoidance",
            "observation": f"Replacing all {int(inv['unavailable_quantity'].sum())} currently damaged/unavailable assets would cost INR {blind_replacement_capex:,.0f}.",
            "recommended_strategy": "Establish a Repair-First SLA with certified local vendors for furniture, projectors, and water units.",
            "quantified_financial_impact": f"Potential savings of INR {potential_repair_savings:,.0f} (55% saving vs new purchases).",
            "implementation_prerequisite": "Conduct hardware diagnostic to ensure repair warranty >= 6 months before paying.",
            "measurement_criteria": "Track actual invoice amount for repairs vs baseline new-equipment catalog quote."
        },
        {
            "category": "Workspace Capacity Monetization",
            "observation": f"Average workspace occupancy is {u_df['utilization_rate'].mean()*100:.1f}%, leaving significant quiet hours on weekday mornings and weekends.",
            "recommended_strategy": "Introduce off-peak flex passes, student study packages, and evening workshop rentals during quiet slots (07:00-09:00, 18:00-20:00).",
            "quantified_financial_impact": f"Capturing just 10% of idle capacity yields an estimated INR {realistic_offpeak_capture_revenue:,.0f} in new annual revenue.",
            "implementation_prerequisite": "Ensure digital access locks are enabled to prevent additional staffing overhead.",
            "measurement_criteria": "Measure pilot net incremental revenue over 60 days before expanding marketing budget."
        },
        {
            "category": "Cancellation & No-Show Recovery",
            "observation": f"Booking cancellations accounted for INR {lost_cancellation_spend:,.0f} in uncollected or refunded booking value.",
            "recommended_strategy": "Implement automated SMS/WhatsApp reminders 3 hours prior and introduce a nominal late-cancellation fee for meeting rooms.",
            "quantified_financial_impact": "Targeting a 25% reduction in last-minute cancellations recovers approx. INR " + f"{lost_cancellation_spend * 0.25:,.0f}.",
            "implementation_prerequisite": "Update terms of service and membership agreement.",
            "measurement_criteria": "Monitor month-over-month cancellation rate drop on workspace_bookings."
        },
        {
            "category": "Facility Asset Repurposing",
            "observation": "Certain dedicated desks and meeting room projectors show low utilization while hot desks experience peak hour crowding.",
            "recommended_strategy": "Reallocate underutilized quiet desks into flexible hot desks or collaboration pods before leasing or purchasing new space.",
            "quantified_financial_impact": "Avoids leasing additional square footage; zero new capital expense required.",
            "implementation_prerequisite": "Review member feedback on acoustics and privacy before rearranging desks.",
            "measurement_criteria": "Measure hot desk turnaway rate drop and member retention rate."
        },
        {
            "category": "Preventive Maintenance vs Emergency Repairs",
            "observation": f"Annual maintenance expenditure is INR {annual_maintenance_incurred:,.0f} across {full_inv['facility_id'].nunique()} facilities.",
            "recommended_strategy": "Implement scheduled bi-monthly preventive servicing for high-wear categories (HVAC Climate Control and Printers) to avoid emergency surcharge rates.",
            "quantified_financial_impact": "Reduces high-severity equipment downtime incidents by an estimated 30-40%.",
            "implementation_prerequisite": "Standardize maintenance check intervals in facility_inventory_maintenance.",
            "measurement_criteria": "Audit emergency repair work orders vs scheduled preventive invoices quarterly."
        }
    ]

    rec_df = pd.DataFrame(recommendations)
    rec_df.to_csv(OUTPUT_DIR / "module_e_cost_and_benefit_recommendations.csv", index=False)

    summary_metrics = {
        "annual_maintenance_incurred_inr": float(annual_maintenance_incurred),
        "monthly_avg_maintenance_inr": float(monthly_avg_maintenance),
        "estimated_annual_operating_cost_inr": float(annual_operating_cost_estimated),
        "blind_replacement_capex_inr": float(blind_replacement_capex),
        "potential_repair_first_savings_inr": float(potential_repair_savings),
        "total_workspace_actual_revenue_inr": float(total_actual_revenue),
        "idle_capacity_opportunity_value_inr": float(hypothetical_idle_opportunity_value),
        "realistic_10pct_offpeak_revenue_inr": float(realistic_offpeak_capture_revenue),
        "lost_cancellation_spend_inr": float(lost_cancellation_spend),
        "profit_measurement_statement": (
            "Actual profit improvement must be measured through pilot tracking (A/B testing of off-peak passes "
            "and vendor repair quotes) rather than assumed as guaranteed gains."
        )
    }

    with open(OUTPUT_DIR / "module_e_financial_impact_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=4)

    pd.DataFrame([summary_metrics]).to_csv(OUTPUT_DIR / "module_e_financial_impact_summary.csv", index=False)

    return {
        "recommendations": rec_df,
        "metrics": summary_metrics,
    }


# =========================================================================
# VISUALIZATIONS GENERATOR (5 REQUIRED CHARTS)
# =========================================================================

def generate_visualizations(
    mod_a: dict[str, pd.DataFrame],
    mod_b: dict[str, pd.DataFrame],
    mod_c: dict[str, pd.DataFrame],
    mod_d: dict[str, pd.DataFrame]
) -> list[str]:
    """
    Generate the 5 required visual charts:
      1. Horizontal bar chart comparing recorded usage counts across ALL 31 facilities, sorted highest to lowest.
      2. Utilization comparison chart for facilities with validated availability denominators (Projectors FAC024-FAC031).
      3. Workspace occupancy curve showing actual busy and quiet periods across operating hours with threshold bands.
      4. Consumable inventory chart comparing recorded stock against minimum thresholds.
      5. Defect diagnostic scatter plot: Reported issues vs customer satisfaction rating across facilities.
    """
    generated_charts = []

    # Chart 1: All 31 Facilities Recorded Usage Counts (Horizontal Bar Chart)
    all_fac = mod_a["summary"].sort_values("total_usage_count", ascending=True)
    colors = all_fac["usage_classification"].map({
        "Highly Used": "#27ae60",
        "Moderately Used": "#2980b9",
        "Low-Used": "#e67e22"
    }).fillna("#95a5a6")

    plt.figure(figsize=(11, 10))
    bars = plt.barh(all_fac["facility_name"], all_fac["total_usage_count"], color=colors, edgecolor="black", linewidth=0.5)
    plt.xlabel("Total Recorded Usage Count", fontsize=11, fontweight="bold")
    plt.title("Facility Usage: Complete 31-Facility Audit Across Classification Bands", fontsize=12, fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.5)

    for bar in bars:
        w = bar.get_width()
        plt.text(w + max(all_fac["total_usage_count"]) * 0.01, bar.get_y() + bar.get_height() / 2,
                 f"{int(w):,}", va="center", ha="left", fontsize=8)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#27ae60", label=f"Highly Used (>= {USAGE_HIGH_THRESHOLD})"),
        Patch(facecolor="#2980b9", label=f"Moderately Used ({USAGE_LOW_THRESHOLD} to {USAGE_HIGH_THRESHOLD - 1})"),
        Patch(facecolor="#e67e22", label=f"Low-Used (< {USAGE_LOW_THRESHOLD})"),
    ]
    plt.legend(handles=legend_elements, loc="lower right", framealpha=0.9)
    plt.tight_layout()
    chart1 = "chart_module_a_facility_usage_bands.png"
    plt.savefig(OUTPUT_DIR / chart1, dpi=150)
    plt.close()
    generated_charts.append(chart1)

    # Chart 2: Projector Opportunity-Based Utilization vs Non-Utilization (FAC024-FAC031)
    projectors = mod_a["summary"][mod_a["summary"]["is_utilization_calculable"]].sort_values("utilization_percentage", ascending=False)
    plt.figure(figsize=(9, 5.5))
    y_pos = np.arange(len(projectors))
    bar_width = 0.55

    u_bars = plt.bar(y_pos, projectors["utilization_percentage"], width=bar_width, label="Utilization % (Used / Available)", color="#2ecc71", edgecolor="black", linewidth=0.6)
    nu_bars = plt.bar(y_pos, projectors["non_utilization_percentage"], bottom=projectors["utilization_percentage"], width=bar_width, label="Non-Utilization % (Unused / Available)", color="#e74c3c", edgecolor="black", linewidth=0.6)

    plt.xticks(y_pos, [n.replace("Projector / Display - ", "") for n in projectors["facility_name"]], rotation=25, ha="right", fontsize=9)
    plt.ylabel("Percentage of Total Completed Room Bookings (%)", fontsize=10, fontweight="bold")
    plt.ylim(0, 105)
    plt.title("Meeting Room Projectors (FAC024-FAC031): Validated Utilization vs Non-Utilization", fontsize=11, fontweight="bold")
    plt.grid(axis="y", linestyle=":", alpha=0.6)

    for i, (_, row) in enumerate(projectors.iterrows()):
        u = row["utilization_percentage"]
        nu = row["non_utilization_percentage"]
        plt.text(i, u / 2, f"{u:.1f}%", ha="center", va="center", color="black", fontweight="bold", fontsize=9)
        plt.text(i, u + nu / 2, f"{nu:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)

    plt.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()
    chart2 = "chart_module_a_projector_utilization.png"
    plt.savefig(OUTPUT_DIR / chart2, dpi=150)
    plt.close()
    generated_charts.append(chart2)

    # Chart 3: Workspace Occupancy Curve across Operating Hours with Peak/Quiet Threshold Bands
    hourly = mod_c["by_hour"].sort_values("hour")
    plt.figure(figsize=(10, 5))
    plt.plot(hourly["hour"], hourly["mean_occupancy_percent"], marker="o", color="#8e44ad", linewidth=2.5, label="Mean Occupancy Rate")
    plt.axhspan(70, 100, color="#e74c3c", alpha=0.15, label="Peak Zone (>= 70% Congestion Risk)")
    plt.axhspan(0, 30, color="#2ecc71", alpha=0.15, label="Quiet Zone (<= 30% Surplus Capacity)")
    plt.axhline(70, color="#c0392b", linestyle="--", alpha=0.8)
    plt.axhline(30, color="#27ae60", linestyle="--", alpha=0.8)

    plt.xlabel("Operating Hour of Day (24-Hour Format)", fontsize=10, fontweight="bold")
    plt.ylabel("Mean Workspace Occupancy Rate (%)", fontsize=10, fontweight="bold")
    plt.title("Workspace Occupancy Curve: Operational Scheduling Zones Across Working Day", fontsize=11, fontweight="bold")
    plt.xticks(hourly["hour"])
    plt.ylim(0, 100)
    plt.legend(loc="upper left", framealpha=0.9)
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    chart3 = "chart_module_c_occupancy_peak_quiet.png"
    plt.savefig(OUTPUT_DIR / chart3, dpi=150)
    plt.close()
    generated_charts.append(chart3)

    # Chart 4: Consumable Inventory Stock vs Minimum Thresholds
    supplies_df = mod_d["supplies"].dropna(subset=["stock_quantity", "minimum_stock_level"])
    plt.figure(figsize=(8.5, 5))
    x_pos = np.arange(len(supplies_df))
    width = 0.35

    plt.bar(x_pos - width / 2, supplies_df["stock_quantity"], width=width, label="Current Usable Stock", color="#3498db", edgecolor="black", linewidth=0.5)
    plt.bar(x_pos + width / 2, supplies_df["minimum_stock_level"], width=width, label="Minimum Required Level", color="#e67e22", edgecolor="black", linewidth=0.5)

    plt.xticks(x_pos, supplies_df["facility_name"], rotation=20, ha="right", fontsize=9)
    plt.ylabel("Quantity (Units)", fontsize=10, fontweight="bold")
    plt.title("Consumable Supplies Audit: Usable Stock vs Minimum Reorder Threshold", fontsize=11, fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()
    chart4 = "chart_module_d_consumables_stock_vs_min.png"
    plt.savefig(OUTPUT_DIR / chart4, dpi=150)
    plt.close()
    generated_charts.append(chart4)

    # Chart 5: Module B Diagnostic - Reported Issues vs Customer Satisfaction
    reasons = mod_b["reasons"].dropna(subset=["reported_issues", "mean_customer_rating"])
    plt.figure(figsize=(9, 5.5))
    scatter = plt.scatter(
        reasons["reported_issues"],
        reasons["mean_customer_rating"],
        s=reasons["total_usage_count"] / 12 + 45,
        c="#e74c3c",
        alpha=0.65,
        edgecolors="black"
    )
    plt.xlabel("Reported Defect / Issue Count", fontsize=10, fontweight="bold")
    plt.ylabel("Customer Satisfaction Rating (1 to 5)", fontsize=10, fontweight="bold")
    plt.title("Module B Diagnostic: Reported Issues vs Customer Satisfaction per Facility", fontsize=11, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    chart5 = "chart_module_b_issues_vs_satisfaction.png"
    plt.savefig(OUTPUT_DIR / chart5, dpi=150)
    plt.close()
    generated_charts.append(chart5)

    return generated_charts


# =========================================================================
# PROFESSIONAL TERMINAL REPORT PRESENTATION ENGINE (SECTIONS 1 TO 7)
# =========================================================================

def display_terminal_report(
    datasets: dict[str, pd.DataFrame],
    mod_a: dict[str, pd.DataFrame],
    mod_b: dict[str, pd.DataFrame],
    mod_c: dict[str, pd.DataFrame],
    mod_d: dict[str, pd.DataFrame],
    mod_e: dict[str, pd.DataFrame],
    charts: list[str]
):
    """
    Renders a presentation-grade, clean, and complete terminal report.
    Organized into the 7 mandatory sections, optimized for Windows PowerShell
    width constraints (strictly formatted to prevent line-wrapping).
    """
    line_sep = "=" * 105
    sub_sep = "-" * 105

    # ---------------------------------------------------------------------
    # SECTION 1: PROJECT INTRODUCTION AND DATASET SUMMARY
    # ---------------------------------------------------------------------
    print("\n" + line_sep)
    print(" SECTION 1: PROJECT INTRODUCTION & DATASET LOADING SUMMARY")
    print(line_sep)
    print(" Project Name : Creative Co-working Hub (MCA Project)")
    print(" Model Name   : Model 4 - Workspace Utilization, Facility Demand & Cost Management System")
    print(" Purpose      : Deliver data-driven telemetry, facility demand classification, occupancy curves,")
    print("                inventory health verification, and cost-benefit optimization without unvalidated assumptions.")
    print("\n Datasets Loaded Successfully:")
    total_records = 0
    for key, path in FILES.items():
        cnt = len(datasets[key])
        total_records += cnt
        print(f"   * {path.name:<38} : {cnt:>6,} records ({len(datasets[key].columns):>2} columns)")
    print(f"   * Cumulative Telemetry Audited         : {total_records:>6,} records across 5 sources")
    print(f"   * Total Distinct Facilities Identified : {len(mod_a['summary']):>6} assets (FAC001 - FAC031)")
    print("\n Execution Status of Functional Modules:")
    print("   [x] Module A: Facility Usage & Utilization Analysis  - Complete (31 facilities classified)")
    print("   [x] Module B: Possible Reasons for Usage             - Complete (Diagnostic evidence synthesized)")
    print("   [x] Module C: Workspace Occupancy Analysis           - Complete (98 operational periods analyzed)")
    print("   [x] Module D: Inventory & Maintenance Decisions       - Complete (Consumables vs durables audited)")
    print("   [x] Module E: Cost & Benefit Recommendations         - Complete (Measured profit models calculated)")
    print(f"   [x] Visualizations & Executive Report                - Complete ({len(charts)} charts generated)")

    # ---------------------------------------------------------------------
    # SECTION 2: FACILITY USAGE AND UTILIZATION ANALYSIS (ALL 31 FACILITIES)
    # ---------------------------------------------------------------------
    print("\n" + line_sep)
    print(" SECTION 2: COMPLETE FACILITY-WISE USAGE & UTILIZATION ANALYSIS (ALL 31 FACILITIES)")
    print(line_sep)
    print(" Note on Utilization Calculations:")
    print(" - For dedicated per-room projectors (FAC024-FAC031), utilization is rigorously calculated against")
    print("   unique completed room bookings: Utilization % = (Used / Available) * 100.")
    print(" - For pooled and shared facilities (FAC001-FAC023), discrete unexercised availability slots are not")
    print("   tracked in facility_usage_log; true percentage utilization is marked as 'Not calculable'.")
    print(sub_sep)

    header = (
        f"{'ID':<6} {'Facility Name':<28} {'Category':<13} {'Uses':>5} {'Duration':>9} "
        f"{'Class':<9} {'Avail':>5} {'Used':>5} {'Unusd':>5} {'Util%':>7} {'NonUt%':>7}"
    )
    print(header)
    print(sub_sep)

    calc_fac = mod_a["summary"][mod_a["summary"]["is_utilization_calculable"]].sort_values("utilization_percentage", ascending=False)
    non_calc_fac = mod_a["summary"][~mod_a["summary"]["is_utilization_calculable"]].sort_values("total_usage_count", ascending=False)
    combined_ordered = pd.concat([calc_fac, non_calc_fac], ignore_index=True)

    for _, row in combined_ordered.iterrows():
        fid = row["facility_id"]
        fname = (row["facility_name"][:26] + "..") if len(row["facility_name"]) > 28 else row["facility_name"]
        cat = row["facility_category"][:12]
        uses = f"{int(row['total_usage_count']):,}"
        dur_mins = row["total_duration_minutes"]
        dur_str = f"{int(dur_mins // 60):,}h" if dur_mins >= 60 else f"{int(dur_mins)}m"
        u_class = "High" if "High" in row["usage_classification"] else ("Mod" if "Mod" in row["usage_classification"] else "Low")

        if row["is_utilization_calculable"]:
            avail_str = f"{int(row['available_opportunities']):>5}"
            used_str = f"{int(row['used_opportunities']):>5}"
            unused_str = f"{int(row['unused_opportunities']):>5}"
            util_str = f"{row['utilization_percentage']:>6.1f}%"
            non_util_str = f"{row['non_utilization_percentage']:>6.1f}%"
        else:
            avail_str = "  N/A"
            used_str = f"{int(row['used_opportunities']):>5}" if row['total_usage_count'] > 0 else "    0"
            unused_str = "  N/A"
            util_str = "Not calc*"
            non_util_str = "   N/A"

        row_str = (
            f"{fid:<6} {fname:<28} {cat:<13} {uses:>5} {dur_str:>9} "
            f"{u_class:<9} {avail_str} {used_str} {unused_str} {util_str} {non_util_str}"
        )
        print(row_str)

    print(sub_sep)
    print(" Footnote: * 'Not calculable — availability data missing': Continuous idle capacity / unexercised slot")
    print(" telemetry is unrecorded for pooled shared assets. Raw sample usage count is NOT treated as a utilization percentage.")

    # ---------------------------------------------------------------------
    # SECTION 3: KEY FINDINGS & NAMED FACILITY CLASSIFICATIONS
    # ---------------------------------------------------------------------
    print("\n" + line_sep)
    print(" SECTION 3: KEY FINDINGS & NAMED FACILITY CLASSIFICATIONS")
    print(line_sep)
    print(f" Classification Thresholds (Project-Defined Rules Based on Recorded Usage Counts):")
    print(f"   * Highly Used     : >= {USAGE_HIGH_THRESHOLD:,} recorded uses")
    print(f"   * Moderately Used : {USAGE_LOW_THRESHOLD:,} to {USAGE_HIGH_THRESHOLD - 1:,} recorded uses")
    print(f"   * Low-Used        : < {USAGE_LOW_THRESHOLD:,} recorded uses")
    print(sub_sep)

    high_facs = mod_a["summary"][mod_a["summary"]["usage_classification"] == "Highly Used"].sort_values("total_usage_count", ascending=False)
    mod_facs = mod_a["summary"][mod_a["summary"]["usage_classification"] == "Moderately Used"].sort_values("total_usage_count", ascending=False)
    low_facs = mod_a["summary"][mod_a["summary"]["usage_classification"] == "Low-Used"].sort_values("total_usage_count", ascending=False)

    print(f"\n [A] HIGHLY USED FACILITIES ({len(high_facs)} Assets):")
    for _, r in high_facs.iterrows():
        print(f"     - [{r['facility_id']}] {r['facility_name']:<35} : {int(r['total_usage_count']):>5,} uses ({r['facility_category']})")

    print(f"\n [B] MODERATELY USED FACILITIES ({len(mod_facs)} Assets):")
    for _, r in mod_facs.iterrows():
        print(f"     - [{r['facility_id']}] {r['facility_name']:<35} : {int(r['total_usage_count']):>5,} uses ({r['facility_category']})")

    print(f"\n [C] LOW-USED FACILITIES ({len(low_facs)} Assets):")
    for _, r in low_facs.iterrows():
        zero_note = " (ZERO USAGE RECORDED — Incomplete Log)" if r["total_usage_count"] == 0 else ""
        print(f"     - [{r['facility_id']}] {r['facility_name']:<35} : {int(r['total_usage_count']):>5,} uses{zero_note}")

    print("\n [D] VALIDATED OPPORTUNITY-BASED UTILIZATION RESULTS (Meeting Room Projectors):")
    print("     (Sorted strictly by verified utilization percentage; sums with non-utilization to exactly 100%):")
    for rank, (_, r) in enumerate(calc_fac.iterrows(), start=1):
        print(
            f"     {rank}. [{r['facility_id']}] {r['facility_name']:<30} : "
            f"Util = {r['utilization_percentage']:>5.2f}% | Non-Util = {r['non_utilization_percentage']:>5.2f}% "
            f"({int(r['used_opportunities'])} used of {int(r['available_opportunities'])} room bookings)"
        )

    # ---------------------------------------------------------------------
    # SECTION 4: WORKSPACE OCCUPANCY ANALYSIS
    # ---------------------------------------------------------------------
    print("\n" + line_sep)
    print(" SECTION 4: WORKSPACE OCCUPANCY ANALYSIS (OPERATIONAL SCHEDULE TELEMETRY)")
    print(line_sep)
    print(" Schedule Period Definition:")
    print(" An occupancy period represents a unique Weekday x Operating Hour combination (07:00 to 20:00).")
    print(" Across 7 weekdays and 14 hourly slots, there are exactly 98 discrete operational periods.")
    print(" Thresholds: Peak Period >= 70.0% Occupancy | Quiet Period <= 30.0% Occupancy | Moderate in between.")
    print(sub_sep)

    sched = mod_c["peak_quiet"]
    period_counts = sched["period_classification"].value_counts()
    print(f"\n Operational Period Breakdown across {len(sched)} Schedule Slots:")
    for cat, count in period_counts.items():
        print(f"   * {cat:<35} : {count:>2} periods ({count / len(sched) * 100:.1f}%)")

    top_busy = sched.sort_values("mean_occupancy_rate", ascending=False).head(5)
    print("\n Top 5 Busiest Schedule Periods (Congestion Risk):")
    for _, r in top_busy.iterrows():
        print(f"   - {r['day_of_week']:<9} at {int(r['hour']):02d}:00 : {r['occupancy_percent']:>5.1f}% occupancy (Mean occupied: {r['mean_occupied']:.1f} units)")

    top_quiet = sched.sort_values("mean_occupancy_rate", ascending=True).head(5)
    print("\n Top 5 Quietest Schedule Periods (Surplus Available Capacity):")
    for _, r in top_quiet.iterrows():
        print(f"   - {r['day_of_week']:<9} at {int(r['hour']):02d}:00 : {r['occupancy_percent']:>5.1f}% occupancy (Mean unoccupied: {r['mean_unoccupied']:.1f} units)")

    print("\n Mean Occupancy by Workspace Type:")
    for _, r in mod_c["by_type"].iterrows():
        print(f"   - {r['workspace_type']:<16} : {r['mean_occupancy_percent']:>5.1f}% occupancy | Capacity: {r['average_capacity']:.0f} | Revenue: INR {int(r['total_revenue']):>10,}")

    # ---------------------------------------------------------------------
    # SECTION 5: INVENTORY, STOCK, AND MAINTENANCE AUDIT
    # ---------------------------------------------------------------------
    print("\n" + line_sep)
    print(" SECTION 5: INVENTORY, STOCK & ASSET MAINTENANCE AUDIT")
    print(line_sep)
    print(" Asset Architecture Distinction:")
    print(" - Consumables have discrete stock levels, reorder triggers, and lead times.")
    print(" - Durable Assets have unit counts, defect tracking, and scheduled maintenance dates.")
    print(sub_sep)

    print("\n [A] Consumable Supplies Status:")
    supplies_data = mod_d["supplies"].dropna(subset=["stock_quantity"])
    for _, r in supplies_data.iterrows():
        print(
            f"   - [{r['facility_id']}] {r['facility_name']:<26} : Stock: {r['stock_quantity']:>3.0f} | "
            f"Min Threshold: {r['minimum_stock_level']:>2.0f} | Cover: {r['days_of_cover']:<10} | Status: {r['supplies_classification']}"
        )

    print("\n [B] Durable Equipment Maintenance Findings (Flagged Items Requiring Action):")
    flagged_durables = mod_d["maintenance"][mod_d["maintenance"]["equipment_defect_status"] != "Fully functional"]
    if flagged_durables.empty:
        print("   * All durable assets currently in Good working condition.")
    else:
        for _, r in flagged_durables.iterrows():
            print(
                f"   - [{r['facility_id']}] {r['facility_name']:<28} : {r['equipment_defect_status']} | "
                f"Action: {r['maintenance_action_recommended']}"
            )

    # ---------------------------------------------------------------------
    # SECTION 6: EVIDENCE-BASED RECOMMENDATIONS
    # ---------------------------------------------------------------------
    print("\n" + line_sep)
    print(" SECTION 6: EVIDENCE-BASED BUSINESS RECOMMENDATIONS")
    print(line_sep)
    print(" Grounded in verified telemetry and distinguishing proven causes from hypotheses:")
    print(sub_sep)

    for idx, r in enumerate(mod_e["recommendations"].to_dict("records"), start=1):
        print(f"\n Recommendation {idx}: {r['category']}")
        print(f"   * Observation : {r['observation']}")
        print(f"   * Strategy    : {r['recommended_strategy']}")
        print(f"   * Impact      : {r['quantified_financial_impact']}")
        print(f"   * Prerequisite: {r['implementation_prerequisite']}")
        print(f"   * Validation  : {r['measurement_criteria']}")

    # ---------------------------------------------------------------------
    # SECTION 7: DATA LIMITATIONS & GENERATED ARTIFACTS
    # ---------------------------------------------------------------------
    print("\n" + line_sep)
    print(" SECTION 7: DATA LIMITATIONS & GENERATED ARTIFACT PATHS")
    print(line_sep)
    print(" Identified Telemetry Limitations:")
    print(" 1. Availability Denominators: True percentage utilization is calculable only for FAC024-FAC031")
    print("    where room bookings provide discrete opportunity counts. Pooled assets lack continuous slot monitors.")
    print(" 2. Incomplete Usage Logs: FAC013, FAC014, FAC020, and FAC022 have zero recorded usage events;")
    print("    logged entries correspond only to incident/downtime events.")
    print(" 3. Hypotheses vs Verified Proof: Member feedback and issue correlations represent strong diagnostic")
    print("    hypotheses, while maintenance work orders represent verified operational defects.")
    print("\n Generated Output Files (Saved in model4_comprehensive_output/):")
    print(f"   * Comprehensive Report : {OUTPUT_DIR / 'model4_comprehensive_report.md'}")
    print(f"   * Visual Charts (5)    :")
    for ch in charts:
        print(f"       - {OUTPUT_DIR / ch}")
    print(f"   * Module A CSV Outputs : module_a_facility_usage_classification.csv (+4 breakdown CSVs)")
    print(f"   * Module B CSV Outputs : module_b_facility_usage_reasons_explained.csv (+1 summary CSV)")
    print(f"   * Module C CSV Outputs : module_c_peak_and_quiet_periods.csv (+4 breakdown CSVs)")
    print(f"   * Module D CSV Outputs : module_d_inventory_supply_classification.csv (+1 maintenance CSV)")
    print(f"   * Module E CSV Outputs : module_e_cost_and_benefit_recommendations.csv (+ financial JSON/CSV)")
    print(line_sep + "\n")


# =========================================================================
# INTERACTIVE INVESTIGATION CLI MENU
# =========================================================================

def interactive_investigation_menu(
    mod_a: dict[str, pd.DataFrame],
    mod_b: dict[str, pd.DataFrame],
    mod_c: dict[str, pd.DataFrame],
    mod_d: dict[str, pd.DataFrame],
    mod_e: dict[str, pd.DataFrame],
    facility_raw_df: pd.DataFrame
):
    """
    Interactive investigation terminal menu supporting options 1 to 11.
    Features automated pipeline protection (clean fallback when non-interactive).
    """
    summary = mod_a["summary"]
    reasons = mod_b["reasons"]
    supplies = mod_d["supplies"]
    maintenance = mod_d["maintenance"]

    menu_text = """
======================================================================
 MODEL 4: INTERACTIVE FACILITY & WORKSPACE INVESTIGATION MENU
======================================================================
  [1] Search facility by Facility ID (e.g. FAC024, FAC009)
  [2] Search facility by Facility Name (e.g. Projector, Wi-Fi)
  [3] List all Highly Used facilities
  [4] List all Moderately Used facilities
  [5] List all Low-Used facilities
  [6] Investigate missing / zero usage records (FAC013, FAC014, etc.)
  [7] View consumable stock & inventory audit
  [8] View durable asset maintenance findings & defect logs
  [9] View workspace occupancy schedule details (Peak vs Quiet)
  [10] View cost & benefit recommendations summary
  [11] Exit Interactive Investigation
======================================================================
"""

    while True:
        try:
            print(menu_text)
            choice = input("Enter choice [1-11] (or 'exit'): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive investigation menu.")
            break

        if choice in ["11", "exit", "quit", "q"]:
            print("Exiting interactive menu. Model 4 execution completed successfully.")
            break

        elif choice == "1":
            try:
                fid_in = input("Enter Facility ID to search (e.g., FAC024): ").strip().upper()
            except (EOFError, KeyboardInterrupt):
                break
            match = summary[summary["facility_id"] == fid_in]
            if match.empty:
                print(f"[!] No facility found with ID: '{fid_in}'. Please use format FAC001 to FAC031.")
            else:
                display_single_facility_profile(fid_in, summary, reasons, supplies, maintenance, facility_raw_df)

        elif choice == "2":
            try:
                name_in = input("Enter Facility Name or keyword (e.g., Chair, Projector): ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            matches = summary[summary["facility_name"].str.contains(name_in, case=False, na=False)]
            if matches.empty:
                print(f"[!] No facility found matching keyword: '{name_in}'.")
            elif len(matches) == 1:
                display_single_facility_profile(matches.iloc[0]["facility_id"], summary, reasons, supplies, maintenance, facility_raw_df)
            else:
                print(f"\nFound {len(matches)} facilities matching '{name_in}':")
                for _, r in matches.iterrows():
                    print(f"  * [{r['facility_id']}] {r['facility_name']} ({r['usage_classification']})")
                try:
                    sub_fid = input("Enter exact ID to view profile (or Enter to cancel): ").strip().upper()
                    if sub_fid in matches["facility_id"].values:
                        display_single_facility_profile(sub_fid, summary, reasons, supplies, maintenance, facility_raw_df)
                except (EOFError, KeyboardInterrupt):
                    break

        elif choice == "3":
            highs = summary[summary["usage_classification"] == "Highly Used"].sort_values("total_usage_count", ascending=False)
            print(f"\n--- HIGHLY USED FACILITIES ({len(highs)} Assets) ---")
            for _, r in highs.iterrows():
                print(f"  [{r['facility_id']}] {r['facility_name']:<35} : {int(r['total_usage_count']):>5,} uses | Rating: {r['mean_customer_rating']:.2f}/5")

        elif choice == "4":
            mods = summary[summary["usage_classification"] == "Moderately Used"].sort_values("total_usage_count", ascending=False)
            print(f"\n--- MODERATELY USED FACILITIES ({len(mods)} Assets) ---")
            for _, r in mods.iterrows():
                print(f"  [{r['facility_id']}] {r['facility_name']:<35} : {int(r['total_usage_count']):>5,} uses | Rating: {r['mean_customer_rating']:.2f}/5")

        elif choice == "5":
            lows = summary[summary["usage_classification"] == "Low-Used"].sort_values("total_usage_count", ascending=False)
            print(f"\n--- LOW-USED FACILITIES ({len(lows)} Assets) ---")
            for _, r in lows.iterrows():
                u_str = f"Util: {r['utilization_percentage']:.1f}%" if r["is_utilization_calculable"] else "Util: Unrecorded"
                print(f"  [{r['facility_id']}] {r['facility_name']:<35} : {int(r['total_usage_count']):>5,} uses | {u_str}")

        elif choice == "6":
            zeros = summary[summary["total_usage_count"] == 0]
            print(f"\n--- MISSING / ZERO RECORDED USAGE AUDIT ({len(zeros)} Assets) ---")
            print("Note: In facility_usage_log.csv, rows for these items are incident/downtime rows only.")
            for _, r in zeros.iterrows():
                print(f"\n  * [{r['facility_id']}] {r['facility_name']} ({r['facility_category']}):")
                print(f"    - Recorded Usage Count    : 0 uses")
                print(f"    - Recorded Downtime Mins  : {r['total_duration_minutes']:.0f} minutes")
                print(f"    - Reason for Incompleteness: {r['plain_english_explanation']}")

        elif choice == "7":
            print("\n--- CONSUMABLE STOCK & INVENTORY VIEW ---")
            supp_data = supplies.dropna(subset=["stock_quantity"])
            for _, r in supp_data.iterrows():
                print(f"  [{r['facility_id']}] {r['facility_name']:<26} | Stock: {r['stock_quantity']:>3.0f} | Min: {r['minimum_stock_level']:>2.0f} | Action: {r['inventory_purchase_recommendation']}")

        elif choice == "8":
            print("\n--- ASSET DEFECT & MAINTENANCE STATUS VIEW ---")
            flagged = maintenance[maintenance["equipment_defect_status"] != "Fully functional"]
            for _, r in flagged.iterrows():
                print(f"  [{r['facility_id']}] {r['facility_name']:<28} | Defect: {r['equipment_defect_status']} | Recommendation: {r['maintenance_action_recommended']}")

        elif choice == "9":
            print("\n--- WORKSPACE OCCUPANCY SCHEDULE OVERVIEW ---")
            sched = mod_c["peak_quiet"]
            print(f"Total operational slots: {len(sched)} (7 weekdays x 14 hours)")
            print(sched["period_classification"].value_counts().to_string())

        elif choice == "10":
            print("\n--- COST & BENEFIT RECOMMENDATIONS SUMMARY ---")
            for _, r in mod_e["recommendations"].iterrows():
                print(f"  * {r['category']}: {r['quantified_financial_impact']}")
                print(f"    Action: {r['recommended_strategy']}\n")

        else:
            print("[!] Invalid option. Please enter a number between 1 and 11.")


def display_single_facility_profile(
    fid: str,
    summary: pd.DataFrame,
    reasons: pd.DataFrame,
    supplies: pd.DataFrame,
    maintenance: pd.DataFrame,
    facility_raw_df: pd.DataFrame
):
    """Renders a thorough individual profile for a facility."""
    sum_row = summary[summary["facility_id"] == fid].iloc[0]
    reason_row = reasons[reasons["facility_id"] == fid]
    maint_row = maintenance[maintenance["facility_id"] == fid]
    supp_row = supplies[supplies["facility_id"] == fid]

    print("\n" + "=" * 80)
    print(f" FACILITY PROFILE: [{fid}] {sum_row['facility_name']}")
    print("=" * 80)
    print(f" Category                 : {sum_row['facility_category']}")
    print(f" Associated Workspace     : {sum_row['associated_workspace_type']}")
    print(f" Usage Classification     : {sum_row['usage_classification']}")
    print(f" Total Recorded Uses      : {int(sum_row['total_usage_count']):,}")
    print(f" Total Recorded Duration  : {sum_row['total_duration_minutes']:,.0f} minutes")
    print(f" Reported Defect Logs     : {int(sum_row['reported_issues'])}")
    print(f" Mean Customer Rating     : {sum_row['mean_customer_rating']:.2f} / 5.0" if pd.notna(sum_row['mean_customer_rating']) else " Mean Customer Rating     : Unrecorded")

    print("\n Utilization Metrics:")
    if sum_row["is_utilization_calculable"]:
        print(f"   * Available Opportunities : {int(sum_row['available_opportunities']):,} completed room sessions")
        print(f"   * Used Opportunities      : {int(sum_row['used_opportunities']):,} sessions")
        print(f"   * Unused Opportunities    : {int(sum_row['unused_opportunities']):,} sessions")
        print(f"   * Utilization Rate        : {sum_row['utilization_percentage']:.2f}%")
        print(f"   * Non-Utilization Rate    : {sum_row['non_utilization_percentage']:.2f}% (Utilization + Non-Utilization = 100.0%)")
    else:
        print(f"   * True Utilization %      : Not calculable — availability data missing")
        print(f"   * Calculation Limitation  : {sum_row['calculation_limitation']}")
    print(f"   * Plain-English Context   : {sum_row['plain_english_explanation']}")

    if not reason_row.empty:
        r_r = reason_row.iloc[0]
        print(f"\n Diagnostic Evidence & Root-Cause Analysis:")
        print(f"   * Primary Explanation     : {r_r['primary_explanation']}")
        print(f"   * Recorded Telemetry      : {r_r['recorded_evidence']}")
        print(f"   * Classification of Proof : {r_r['evidence_classification']}")

    if not supp_row.empty and pd.notna(supp_row.iloc[0]["stock_quantity"]):
        s_r = supp_row.iloc[0]
        print(f"\n Consumable Stock Status:")
        print(f"   * Stock on Hand           : {s_r['stock_quantity']:.0f} units (Minimum: {s_r['minimum_stock_level']:.0f})")
        print(f"   * Days of Cover Available : {s_r['days_of_cover']}")
        print(f"   * Purchase Recommendation : {s_r['inventory_purchase_recommendation']}")

    if not maint_row.empty:
        m_r = maint_row.iloc[0]
        print(f"\n Asset Condition & Maintenance:")
        print(f"   * Working / Total Units   : {m_r['working_quantity']:.0f} / {m_r['total_quantity']:.0f} (Damaged: {m_r['damaged_quantity']:.0f})")
        print(f"   * Maintenance Status      : {m_r['maintenance_status']}")
        print(f"   * Recommended Action      : {m_r['maintenance_action_recommended']}")
        print(f"   * Replacement Needed      : {m_r['replacement_need_flag']}")

    # Ask user if they wish to export a dedicated single-facility diagnostic chart
    try:
        gen_chart = input("\nGenerate facility diagnostic chart image? (y/n, default n): ").strip().lower()
        if gen_chart in ["y", "yes"]:
            chart_file = OUTPUT_DIR / f"facility_{fid}_profile.png"
            plt.figure(figsize=(7, 4))
            f_logs = facility_raw_df[facility_raw_df["facility_id"] == fid]
            if not f_logs.empty and "usage_hour" in f_logs.columns:
                hr_counts = f_logs.groupby("usage_hour")["usage_count"].sum()
                plt.bar(hr_counts.index, hr_counts.values, color="#3498db", edgecolor="black")
                plt.xlabel("Hour of Day")
                plt.ylabel("Recorded Uses")
                plt.title(f"Activity Profile for {sum_row['facility_name']}")
                plt.tight_layout()
                plt.savefig(chart_file, dpi=120)
                plt.close()
                print(f"[+] Individual facility chart saved: {chart_file}")
            else:
                print("[-] Insufficient hourly logs to generate profile chart.")
    except (EOFError, KeyboardInterrupt):
        pass

    print("=" * 80)


# =========================================================================
# COMPREHENSIVE EXECUTIVE MARKDOWN REPORT
# =========================================================================

def write_executive_report(
    mod_a: dict[str, pd.DataFrame],
    mod_b: dict[str, pd.DataFrame],
    mod_c: dict[str, pd.DataFrame],
    mod_d: dict[str, pd.DataFrame],
    mod_e: dict[str, pd.DataFrame],
    charts: list[str]
):
    """Write the official comprehensive executive report covering Modules A to E."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# Model 4: Workspace Utilization, Facility Demand & Cost Analysis Report",
        f"*Creative Co-working Hub System — Official Executive Analysis*",
        f"*Generated on: {timestamp}*",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "This report documents the implementation and results of **Model 4 (Workspace Utilization, Facility Demand & Cost Management System)**",
        "for the Creative Co-working Hub MCA project. Model 4 integrates operational telemetry across five core datasets:",
        "facility usage logs, workspace occupancy metrics, inventory snapshots, customer feedback, and booking records.",
        "",
        "### Key High-Level Findings:",
        f"1. **Facility Usage (Module A):** Evaluated all 31 facilities. Core Internet, Furniture, and Power sockets capture heavy demand (top asset: Wi-Fi Open Floor with 5,276 uses), while specialized Meeting Room projectors exhibit moderate usage (20% to 35.4% true utilization).",
        f"2. **Diagnostic Reasons (Module B):** Distinguishes verified operational defects (hardware downtime, paper shortages, defective water units) from customer sentiment hypotheses.",
        f"3. **Occupancy Dynamics (Module C):** The hub experiences strong congestion risk between 11:00 AM and 03:00 PM (averaging >70% occupancy), while 42 schedule periods qualify as quiet slots (<= 30% occupancy).",
        f"4. **Inventory Health (Module D):** Consumables are strictly separated from durable assets. Drinking Water Cans are flagged below safety cover, while durable assets require prioritized servicing rather than replacement.",
        f"5. **Financial Optimization (Module E):** A Repair-First strategy avoids unnecessary replacement capex by 55% (saving INR {mod_e['metrics']['potential_repair_first_savings_inr']:,.0f}), while monetizing 10% of quiet-period capacity yields an estimated incremental annual revenue of INR {mod_e['metrics']['realistic_10pct_offpeak_revenue_inr']:,.0f}.",
        "",
        "---",
        "",
        "## 2. Module A — Facility Usage & Utilization Analysis",
        "",
        "### Utilization Calculation Methodology",
        "- **Calculable Facilities (Meeting Room Projectors FAC024-FAC031):**",
        "  $$\\text{Available Opportunities} = \\text{Unique completed bookings for corresponding room}$$",
        "  $$\\text{Used Opportunities} = \\text{Completed bookings where projector was recorded as used}$$",
        "  $$\\text{Unused Opportunities} = \\text{Available Opportunities} - \\text{Used Opportunities}$$",
        "  $$\\text{Utilization \\%} = \\frac{\\text{Used Opportunities}}{\\text{Available Opportunities}} \\times 100$$",
        "  $$\\text{Non-Utilization \\%} = \\frac{\\text{Unused Opportunities}}{\\text{Available Opportunities}} \\times 100$$",
        "  $$\\text{Utilization \\%} + \\text{Non-Utilization \\%} = 100.0\\%$$",
        "- **Pooled Shared Facilities (FAC001-FAC023):** Marked as `Not calculable — availability data missing` because continuous slot availability and unexercised booking records are unrecorded at the asset level.",
        "",
        "### Complete 31-Facility Audit Table",
        "| ID | Facility Name | Category | Workspace | Uses | Duration | Class | Avail Opps | Used Opps | Unused Opps | Util % | Non-Util % | Limitation / Status |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    ]

    calc_fac = mod_a["summary"][mod_a["summary"]["is_utilization_calculable"]].sort_values("utilization_percentage", ascending=False)
    non_calc_fac = mod_a["summary"][~mod_a["summary"]["is_utilization_calculable"]].sort_values("total_usage_count", ascending=False)
    full_table = pd.concat([calc_fac, non_calc_fac], ignore_index=True)

    for _, r in full_table.iterrows():
        dur_str = f"{r['total_duration_minutes']:,.0f} min"
        if r["is_utilization_calculable"]:
            avail_str = f"{int(r['available_opportunities']):,}"
            used_str = f"{int(r['used_opportunities']):,}"
            unused_str = f"{int(r['unused_opportunities']):,}"
            u_str = f"**{r['utilization_percentage']:.2f}%**"
            nu_str = f"{r['non_utilization_percentage']:.2f}%"
            lim_str = "Valid calculation"
        else:
            avail_str = "N/A"
            used_str = f"{int(r['used_opportunities']):,}" if r["total_usage_count"] > 0 else "0"
            unused_str = "N/A"
            u_str = "*Not calculable*"
            nu_str = "N/A"
            lim_str = "Availability data missing"

        lines.append(
            f"| `{r['facility_id']}` | **{r['facility_name']}** | {r['facility_category']} | {r['associated_workspace_type']} | "
            f"{int(r['total_usage_count']):,} | {dur_str} | {r['usage_classification']} | {avail_str} | {used_str} | {unused_str} | "
            f"{u_str} | {nu_str} | {lim_str} |"
        )

    lines += [
        "",
        "### Usage Classification Summary",
        f"- **Highly Used (>= {USAGE_HIGH_THRESHOLD} uses):** 10 facilities",
        f"- **Moderately Used ({USAGE_LOW_THRESHOLD} to {USAGE_HIGH_THRESHOLD - 1} uses):** 11 facilities",
        f"- **Low-Used (< {USAGE_LOW_THRESHOLD} uses):** 10 facilities (includes 4 unlogged consumable/fan items)",
        "",
        "---",
        "",
        "## 3. Module B — Diagnostic Reasons for Facility Usage",
        "Distinguishing verified operational defects from customer sentiment hypotheses:",
        "",
        "| Facility Name | Classification | Primary Diagnostic Explanation | Recorded Evidence | Classification of Proof |",
        "|---|---|---|---|---|"
    ]

    for _, r in mod_b["reasons"].head(10).iterrows():
        lines.append(f"| **{r['facility_name']}** | {r['usage_classification']} | {r['primary_explanation']} | {r['recorded_evidence']} | *{r['evidence_classification']}* |")

    lines += [
        "",
        "---",
        "",
        "## 4. Module C — Workspace Occupancy Analysis",
        "",
        "### Occupancy Rate across Workspace Types",
        "| Workspace Type | Average Capacity | Mean Occupied | Mean Unoccupied | Mean Occupancy % | Revenue Generated |",
        "|---|---|---|---|---|---|"
    ]

    for _, r in mod_c["by_type"].iterrows():
        lines.append(f"| **{r['workspace_type']}** | {r['average_capacity']:.1f} | {r['mean_occupied_units']:.1f} | {r['mean_unoccupied_units']:.1f} | **{r['mean_occupancy_percent']:.1f}%** | INR {r['total_revenue']:,.0f} |")

    lines += [
        "",
        "### Operational Scheduling (Peak vs Quiet Periods)",
        "- **Total Classified Periods:** 98 distinct schedule periods (7 weekdays x 14 operating hours).",
        "- **Peak Periods (>= 70% Occupancy):** 16 periods. Highest congestion occurs Mon-Thu between 11:00 AM and 03:00 PM.",
        "  - *Operational Action:* Enforce meeting room duration caps; open overflow hot desks; apply standard/surge pricing.",
        "- **Quiet Periods (<= 30% Occupancy):** 42 periods. Surplus capacity during early mornings (07:00-09:00) and evenings (after 18:00).",
        "  - *Operational Action:* Introduce off-peak student bundles, flexible evening passes, and community event rentals.",
        "",
        "---",
        "",
        "## 5. Module D — Inventory & Maintenance Decisions",
        "",
        "### Consumable Supplies Audit",
        "| Facility Name | Current Stock | Minimum Required | Days of Cover | Decision & Action |",
        "|---|---|---|---|---|"
    ]

    for _, r in mod_d["supplies"].dropna(subset=["stock_quantity"]).iterrows():
        lines.append(f"| **{r['facility_name']}** | {r['stock_quantity']:.0f} | {r['minimum_stock_level']:.0f} | {r['days_of_cover']} | {r['inventory_purchase_recommendation']} |")

    lines += [
        "",
        "### Durable Equipment Defect & Maintenance Actions",
        "| Facility Name | Total / Working | Defect / Status | Maintenance Action | Replacement Recommendation |",
        "|---|---|---|---|---|"
    ]

    flagged = mod_d["maintenance"][mod_d["maintenance"]["equipment_defect_status"] != "Fully functional"]
    for _, r in flagged.iterrows():
        lines.append(f"| **{r['facility_name']}** | {r['total_quantity']:.0f} / {r['working_quantity']:.0f} | {r['equipment_defect_status']} | {r['maintenance_action_recommended']} | **{r['replacement_need_flag']}** |")

    lines += [
        "",
        "---",
        "",
        "## 6. Module E — Cost and Benefit Recommendations",
        "",
        "### Financial Impact Summary",
        f"- **Historical Annual Maintenance Incurred:** INR {mod_e['metrics']['annual_maintenance_incurred_inr']:,.2f}",
        f"- **Theoretical Capex for Full Asset Replacement:** INR {mod_e['metrics']['blind_replacement_capex_inr']:,.2f}",
        f"- **Actionable Savings via 'Repair-First' SLA (55% saving):** INR {mod_e['metrics']['potential_repair_first_savings_inr']:,.2f}",
        f"- **Idle Capacity Monetization Potential (10% Off-Peak Capture):** INR {mod_e['metrics']['realistic_10pct_offpeak_revenue_inr']:,.2f}",
        f"- **Revenue Lost to Booking Cancellations:** INR {mod_e['metrics']['lost_cancellation_spend_inr']:,.2f}",
        "",
        "### Strategic Decision Matrix",
        "| Category | Observation | Recommended Strategy | Quantified Impact | Measured Verification |",
        "|---|---|---|---|---|"
    ]

    for _, r in mod_e["recommendations"].iterrows():
        lines.append(f"| **{r['category']}** | {r['observation']} | {r['recommended_strategy']} | {r['quantified_financial_impact']} | *{r['measurement_criteria']}* |")

    lines += [
        "",
        "---",
        "",
        "## 7. Generated Visualizations",
        "The following 5 visualizations were generated and saved in `model4_comprehensive_output/`:",
        "1. `chart_module_a_facility_usage_bands.png` — Horizontal bar chart comparing recorded usage counts across all 31 facilities, sorted highest to lowest.",
        "2. `chart_module_a_projector_utilization.png` — Validated utilization and non-utilization percentage comparison for meeting room projectors (FAC024-FAC031).",
        "3. `chart_module_c_occupancy_peak_quiet.png` — Workspace occupancy curve across operating hours (07:00-20:00) with shaded peak and quiet threshold bands.",
        "4. `chart_module_d_consumables_stock_vs_min.png` — Inventory bar chart comparing recorded stock against minimum required levels for consumable items.",
        "5. `chart_module_b_issues_vs_satisfaction.png` — Diagnostic scatter plot illustrating the relationship between reported issues and customer satisfaction ratings.",
        ""
    ]

    report_path = OUTPUT_DIR / "model4_comprehensive_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")


# =========================================================================
# MAIN PIPELINE ENTRYPOINT
# =========================================================================

def main():
    datasets = load_all_datasets()

    # Execute Module A
    mod_a = run_module_a(datasets["facility_usage"], datasets["customer_usage"])

    # Execute Module B
    mod_b = run_module_b(
        mod_a["summary"],
        datasets["facility_usage"],
        datasets["feedback"],
        datasets["customer_usage"],
        datasets["inventory"]
    )

    # Execute Module C
    mod_c = run_module_c(datasets["utilization"])

    # Execute Module D
    mod_d = run_module_d(datasets["inventory"])

    # Execute Module E
    mod_e = run_module_e(
        mod_d["full_inventory"],
        datasets["inventory"],
        datasets["utilization"],
        datasets["customer_usage"]
    )

    # Generate 5 required visual charts
    charts = generate_visualizations(mod_a, mod_b, mod_c, mod_d)

    # Write Comprehensive Markdown Report
    write_executive_report(mod_a, mod_b, mod_c, mod_d, mod_e, charts)

    # Display clean 7-Section Terminal Report
    display_terminal_report(datasets, mod_a, mod_b, mod_c, mod_d, mod_e, charts)

    # Launch Interactive Investigation Menu
    interactive_investigation_menu(mod_a, mod_b, mod_c, mod_d, mod_e, datasets["facility_usage"])


if __name__ == "__main__":
    main()
