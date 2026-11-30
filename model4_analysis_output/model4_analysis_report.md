# Model 4 - Workspace Utilization, Facility Demand & Cost Analysis

## Purpose
Descriptive and transparent rule-based analysis. No ML model is trained.
Source CSVs are not modified.

## Data provenance
- Explicitly Synthetic datasets are demonstration data.
- Utilization dataset provenance is not established by this script.
- Results describe supplied records; they do not prove causes or guarantee profit.

## Dataset sizes
- utilization: 20440 rows x 22 columns
- customer_usage: 14764 rows x 26 columns
- facility_usage: 13131 rows x 19 columns
- inventory: 372 rows x 30 columns
- feedback: 3400 rows x 13 columns

## Interpretation cautions
- Facility usage bands are relative ranks, not absolute demand thresholds.
- Usage is not adjusted for availability or essential service needs.
- Occupancy is historical, not live.
- Missing stock, demand and cost values are not invented.
- Supplied recommended_action is not treated as ground truth.
- Replacement estimates are scenarios, not confirmed savings.
- Feedback-name matching is exploratory and not causal evidence.

## Output files
- analysis_checks.csv
- chart_utilization_by_hour.png
- chart_utilization_by_workspace_type.png
- facility_category_summary.csv
- facility_feedback_link_summary.csv
- facility_issue_types.csv
- facility_usage_analysis.csv
- facility_usage_by_hour.csv
- feedback_by_facility_and_category.csv
- inventory_decisions_latest_snapshot.csv
- management_recommendations.csv
- workspace_occupancy_by_date_type.csv
- workspace_occupancy_by_hour.csv
- workspace_occupancy_by_type.csv
- workspace_occupancy_by_weekday.csv

## Checks
| Area | Check | Status | Details |
|---|---|---|---|
| utilization | Data loaded | PASS | 20440 rows, 22 columns |
| customer_usage | Data loaded | PASS | 14764 rows, 26 columns |
| facility_usage | Data loaded | PASS | 13131 rows, 19 columns |
| inventory | Data loaded | PASS | 372 rows, 30 columns |
| feedback | Data loaded | PASS | 3400 rows, 13 columns |

## Charts
- chart_utilization_by_workspace_type.png
- chart_utilization_by_hour.png