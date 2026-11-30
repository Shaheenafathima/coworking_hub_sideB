"""Model 4: Workspace Utilization Analysis — data validation only.

Beginner-friendly script. Reads source CSV files from this script's folder,
leaves them unchanged, and writes validation reports and summary CSVs to
model4_validation_output/. No predictive model is trained in this step.

Run: python model4_data_validation.py
Required: pandas (pip install pandas)
"""
from pathlib import Path
from datetime import datetime
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "model4_validation_output"
OUTPUT_DIR.mkdir(exist_ok=True)

FILES = {
    "utilization": "4_workspace_utilization_dataset.csv",
    "customer_usage": "customer_workspace_usage.csv",
    "facility_usage": "facility_usage_log.csv",
    "inventory": "facility_inventory_maintenance.csv",
    "feedback": "customer_feedback.csv",
}

REQUIRED_COLUMNS = {
    "utilization": ["date", "hour", "workspace_type", "total_capacity", "occupied_units", "utilization_rate", "utilization_level", "revenue"],
    "customer_usage": ["booking_id", "member_id", "workspace_id", "workspace_type", "booking_status", "data_origin"],
    "facility_usage": ["facility_id", "booking_id", "facility_category", "facility_issue_reported", "facility_availability_rate", "data_origin"],
    "inventory": ["facility_id", "total_quantity", "working_quantity", "damaged_quantity", "unavailable_quantity", "stock_quantity", "record_date", "data_origin"],
    "feedback": ["booking_id", "feedback_category", "sentiment", "satisfaction_rating", "data_origin"],
}

checks = []
notes = []

def add_check(dataset, check, status, details):
    checks.append({"dataset": dataset, "check": check, "status": status, "details": str(details)})

def read_dataset(key, filename):
    path = BASE_DIR / filename
    if not path.exists():
        add_check(key, "File exists", "FAIL", f"Missing file: {filename}")
        return None
    try:
        df = pd.read_csv(path, low_memory=False)
        add_check(key, "File loaded", "PASS", f"{len(df):,} rows × {len(df.columns)} columns")
        missing_columns = sorted(set(REQUIRED_COLUMNS[key]) - set(df.columns))
        if missing_columns:
            add_check(key, "Required columns", "FAIL", f"Missing: {', '.join(missing_columns)}")
        else:
            add_check(key, "Required columns", "PASS", "All required columns present")
        add_check(key, "Duplicate rows", "PASS" if not df.duplicated().any() else "WARN",
                  f"{int(df.duplicated().sum()):,} fully duplicated rows")
        missing = int(df.isna().sum().sum())
        add_check(key, "Missing cells", "PASS" if missing == 0 else "INFO",
                  f"{missing:,} missing cells across all columns")
        if "data_origin" in df.columns:
            origins = df["data_origin"].fillna("<missing>").astype(str).value_counts().to_dict()
            add_check(key, "Data origin label", "INFO", origins)
        else:
            add_check(key, "Data origin label", "INFO", "No data_origin column; origin cannot be established from this file alone")
        return df
    except Exception as exc:
        add_check(key, "File loaded", "FAIL", repr(exc))
        return None

def main():
    frames = {key: read_dataset(key, filename) for key, filename in FILES.items()}
    u = frames["utilization"]
    c = frames["customer_usage"]
    f = frames["facility_usage"]
    inv = frames["inventory"]
    fb = frames["feedback"]

    if u is not None and set(REQUIRED_COLUMNS["utilization"]).issubset(u.columns):
        u["date"] = pd.to_datetime(u["date"], errors="coerce")
        add_check("utilization", "Date parsing", "PASS" if u["date"].notna().all() else "WARN",
                  f"{u['date'].notna().sum():,}/{len(u):,} dates parsed")
        rate = pd.to_numeric(u["utilization_rate"], errors="coerce")
        cap = pd.to_numeric(u["total_capacity"], errors="coerce")
        occ = pd.to_numeric(u["occupied_units"], errors="coerce")
        valid = cap.gt(0) & rate.notna() & occ.notna()
        difference = (rate[valid] - (occ[valid] / cap[valid])).abs()
        within_rounding = difference.le(0.0011)
        add_check("utilization", "Utilization-rate consistency", "PASS" if within_rounding.all() else "WARN",
                  f"{int(within_rounding.sum()):,}/{len(difference):,} valid rows agree within 0.0011; rates may be rounded")
        add_check("utilization", "Capacity bounds", "PASS" if (cap.gt(0).all() and occ.ge(0).all() and occ.le(cap).all()) else "WARN",
                  f"capacity>0 for all rows: {bool(cap.gt(0).all())}; occupied units within 0..capacity: {bool((occ.ge(0) & occ.le(cap)).all())}")
        if "bookings_cancelled" in u and "bookings_made" in u:
            cancelled = pd.to_numeric(u["bookings_cancelled"], errors="coerce")
            made = pd.to_numeric(u["bookings_made"], errors="coerce")
            add_check("utilization", "Cancelled bookings do not exceed made bookings", "PASS" if cancelled.le(made).all() else "WARN",
                      f"violations: {int((cancelled > made).sum())}")
        workspace_summary = (u.groupby("workspace_type", dropna=False)
            .agg(records=("utilization_rate", "size"), mean_utilization=("utilization_rate", "mean"),
                 mean_revenue=("revenue", "mean"), total_revenue=("revenue", "sum"))
            .reset_index())
        workspace_summary["mean_utilization_pct"] = (workspace_summary["mean_utilization"] * 100).round(2)
        workspace_summary.to_csv(OUTPUT_DIR / "workspace_utilization_summary.csv", index=False)
        hour_summary = (u.groupby("hour", dropna=False)
            .agg(records=("utilization_rate", "size"), mean_utilization=("utilization_rate", "mean"))
            .reset_index().sort_values("hour"))
        hour_summary["mean_utilization_pct"] = (hour_summary["mean_utilization"] * 100).round(2)
        hour_summary.to_csv(OUTPUT_DIR / "hourly_utilization_summary.csv", index=False)
        day_summary = (u.groupby("day_of_week", dropna=False)
            .agg(records=("utilization_rate", "size"), mean_utilization=("utilization_rate", "mean"))
            .reset_index())
        day_summary["mean_utilization_pct"] = (day_summary["mean_utilization"] * 100).round(2)
        day_summary.to_csv(OUTPUT_DIR / "weekday_utilization_summary.csv", index=False)
        add_check("utilization", "Summary files created", "PASS", "Workspace, hourly, and weekday summaries saved")

    if c is not None and "booking_id" in c:
        customer_booking_ids = set(c["booking_id"].dropna().astype(str).str.strip())
        customer_booking_ids.discard("")
        if "booking_status" in c:
            status_summary = c["booking_status"].fillna("<missing>").value_counts().rename_axis("booking_status").reset_index(name="records")
            status_summary.to_csv(OUTPUT_DIR / "booking_status_summary.csv", index=False)
        add_check("customer_usage", "Unique nonblank booking IDs", "INFO", f"{len(customer_booking_ids):,}")
    else:
        customer_booking_ids = set()

    if f is not None:
        if "booking_id" in f and c is not None and "booking_id" in c:
            facility_booking_ids = f["booking_id"].dropna().astype(str).str.strip()
            facility_booking_ids = facility_booking_ids[facility_booking_ids.ne("")]
            unmatched = int((~facility_booking_ids.isin(customer_booking_ids)).sum())
            add_check("facility_usage", "Booking-ID cross-file links", "PASS" if unmatched == 0 else "WARN",
                      (f"{unmatched:,} nonblank facility-log booking IDs do not match customer usage IDs" if unmatched else "All nonblank facility-log booking IDs match customer usage IDs"))
        if "facility_issue_reported" in f:
            issue = pd.to_numeric(f["facility_issue_reported"], errors="coerce")
            issue_count = int(issue.eq(1).sum())
            add_check("facility_usage", "Reported facility issues", "INFO", f"{issue_count:,} rows flagged as issue_reported=1")
            if "facility_category" in f:
                temp = f.assign(_issue=issue.eq(1)).groupby("facility_category", dropna=False).agg(records=("_issue", "size"), issue_records=("_issue", "sum")).reset_index()
                temp["issue_rate_pct"] = (temp["issue_records"] / temp["records"] * 100).round(2)
                temp.to_csv(OUTPUT_DIR / "facility_issue_summary.csv", index=False)
        if "facility_availability_rate" in f:
            avail = pd.to_numeric(f["facility_availability_rate"], errors="coerce")
            out_of_range = int((avail.notna() & ~avail.between(0, 1)).sum())
            add_check("facility_usage", "Availability-rate range", "PASS" if out_of_range == 0 else "WARN",
                      f"{out_of_range:,} nonmissing values outside 0..1; formula/meaning not assumed by this script")
            notes.append("facility_availability_rate is summarized only as a supplied field. Its calculation formula has not been validated, so do not use it as a verified target or ratio yet.")

    if inv is not None and set(["total_quantity", "working_quantity", "damaged_quantity", "unavailable_quantity"]).issubset(inv.columns):
        total = pd.to_numeric(inv["total_quantity"], errors="coerce")
        working = pd.to_numeric(inv["working_quantity"], errors="coerce")
        damaged = pd.to_numeric(inv["damaged_quantity"], errors="coerce")
        unavailable = pd.to_numeric(inv["unavailable_quantity"], errors="coerce")
        unavailable_match = unavailable.eq(total - working)
        add_check("inventory", "Unavailable quantity formula", "PASS" if unavailable_match.all() else "WARN",
                  f"{int(unavailable_match.sum()):,}/{len(inv):,} rows satisfy unavailable = total - working")
        physical_ok = working.ge(0) & damaged.ge(0) & total.ge(0) & (working + damaged).le(total)
        add_check("inventory", "Inventory quantity bounds", "PASS" if physical_ok.all() else "WARN",
                  f"{int((~physical_ok).sum()):,} rows have invalid quantity bounds")
        if "recommended_action" in inv:
            action_summary = inv["recommended_action"].fillna("<missing>").value_counts().rename_axis("recommended_action").reset_index(name="records")
            action_summary.to_csv(OUTPUT_DIR / "inventory_action_summary.csv", index=False)
            notes.append("recommended_action is a supplied field, not ground truth. It should be checked against stock, minimum levels, working/damaged quantities, demand, and maintenance status before being used as a label.")

    if fb is not None:
        if "booking_id" in fb and c is not None and "booking_id" in c:
            fb_ids = fb["booking_id"].dropna().astype(str).str.strip()
            fb_ids = fb_ids[fb_ids.ne("")]
            unmatched_fb = int((~fb_ids.isin(customer_booking_ids)).sum())
            add_check("feedback", "Booking-ID cross-file links", "PASS" if unmatched_fb == 0 else "WARN",
                      f"{unmatched_fb:,} nonblank feedback booking IDs do not match customer usage IDs")
        if set(["sentiment", "satisfaction_rating"]).issubset(fb.columns):
            rating = pd.to_numeric(fb["satisfaction_rating"], errors="coerce")
            # Avoid imposing a sentiment mapping: only flag out-of-range ratings and summarize the supplied labels.
            invalid_rating = int((rating.notna() & ~rating.between(1, 5)).sum())
            add_check("feedback", "Satisfaction-rating range", "PASS" if invalid_rating == 0 else "WARN",
                      f"{invalid_rating:,} nonmissing ratings outside 1..5")
            sentiment_summary = fb.groupby("sentiment", dropna=False).agg(records=("satisfaction_rating", "size"), mean_rating=("satisfaction_rating", "mean")).reset_index()
            sentiment_summary.to_csv(OUTPUT_DIR / "feedback_sentiment_summary.csv", index=False)

    # Save a machine-readable list of all checks.
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(OUTPUT_DIR / "validation_checks.csv", index=False)
    passed = int(checks_df["status"].eq("PASS").sum()) if not checks_df.empty else 0
    warnings = int(checks_df["status"].eq("WARN").sum()) if not checks_df.empty else 0
    failed = int(checks_df["status"].eq("FAIL").sum()) if not checks_df.empty else 0
    info = int(checks_df["status"].eq("INFO").sum()) if not checks_df.empty else 0

    report = [
        "# Model 4 — Workspace Utilization Data Validation Report", "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", "",
        "## Purpose", "This step validates source files and creates descriptive summaries. It does not train a model or modify source CSV files.", "",
        "## Check counts", f"- PASS: {passed}", f"- WARN: {warnings}", f"- FAIL: {failed}", f"- INFO: {info}", "",
        "## Results", "| Dataset | Check | Status | Details |", "|---|---|---|---|"
    ]
    for row in checks:
        details = str(row["details"]).replace("|", "\\|").replace("\n", " ")
        report.append(f"| {row['dataset']} | {row['check']} | {row['status']} | {details} |")
    report += ["", "## Important interpretation notes"]
    report += [f"- {n}" for n in notes] if notes else ["- Review WARN results before selecting a prediction target."]
    report += [
        "- Any file marked `Synthetic` must be described as synthetic demonstration data, not actual coworking-hub operations.",
        "- The original utilization file has no `data_origin` column; its provenance is not established by this script.",
        "- Correlation or descriptive patterns do not prove causes or guarantee higher revenue.",
        "- Do not train until the validation warnings and intended target definition are reviewed.", "",
        "## Output files", "- `validation_checks.csv` — all validation checks", "- `workspace_utilization_summary.csv` — summary by workspace type", "- `hourly_utilization_summary.csv` — summary by hour", "- `weekday_utilization_summary.csv` — summary by day of week", "- `booking_status_summary.csv` — customer booking status counts", "- `facility_issue_summary.csv` — issue rate by facility category", "- `inventory_action_summary.csv` — supplied inventory action counts", "- `feedback_sentiment_summary.csv` — feedback counts and mean rating by sentiment", ""
    ]
    report_path = OUTPUT_DIR / "model4_data_validation_report.md"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print("\nModel 4 data validation finished.")
    print(f"Checks: {passed} PASS | {warnings} WARN | {failed} FAIL | {info} INFO")
    print(f"Report: {report_path}")
    print(f"Machine-readable checks: {OUTPUT_DIR / 'validation_checks.csv'}")
    print("Source CSV files were not changed. No model was trained.")
    if failed:
        print("IMPORTANT: Resolve FAIL checks before continuing.")
    elif warnings:
        print("Review WARN checks in the report before choosing a prediction target.")

if __name__ == "__main__":
    main()
