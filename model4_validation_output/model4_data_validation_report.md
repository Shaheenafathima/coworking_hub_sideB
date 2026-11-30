# Model 4 — Workspace Utilization Data Validation Report

Generated: 2026-10-21 08:27:32

## Purpose
This step validates source files and creates descriptive summaries. It does not train a model or modify source CSV files.

## Check counts
- PASS: 27
- WARN: 0
- FAIL: 0
- INFO: 11

## Results
| Dataset | Check | Status | Details |
|---|---|---|---|
| utilization | File loaded | PASS | 20,440 rows × 22 columns |
| utilization | Required columns | PASS | All required columns present |
| utilization | Duplicate rows | PASS | 0 fully duplicated rows |
| utilization | Missing cells | PASS | 0 missing cells across all columns |
| utilization | Data origin label | INFO | No data_origin column; origin cannot be established from this file alone |
| customer_usage | File loaded | PASS | 14,764 rows × 26 columns |
| customer_usage | Required columns | PASS | All required columns present |
| customer_usage | Duplicate rows | PASS | 0 fully duplicated rows |
| customer_usage | Missing cells | INFO | 53,082 missing cells across all columns |
| customer_usage | Data origin label | INFO | {'Synthetic': 14764} |
| facility_usage | File loaded | PASS | 13,131 rows × 19 columns |
| facility_usage | Required columns | PASS | All required columns present |
| facility_usage | Duplicate rows | PASS | 0 fully duplicated rows |
| facility_usage | Missing cells | INFO | 32,062 missing cells across all columns |
| facility_usage | Data origin label | INFO | {'Synthetic': 13131} |
| inventory | File loaded | PASS | 372 rows × 30 columns |
| inventory | Required columns | PASS | All required columns present |
| inventory | Duplicate rows | PASS | 0 fully duplicated rows |
| inventory | Missing cells | INFO | 1,534 missing cells across all columns |
| inventory | Data origin label | INFO | {'Synthetic': 372} |
| feedback | File loaded | PASS | 3,400 rows × 13 columns |
| feedback | Required columns | PASS | All required columns present |
| feedback | Duplicate rows | PASS | 0 fully duplicated rows |
| feedback | Missing cells | INFO | 2,645 missing cells across all columns |
| feedback | Data origin label | INFO | {'Synthetic': 3400} |
| utilization | Date parsing | PASS | 20,440/20,440 dates parsed |
| utilization | Utilization-rate consistency | PASS | 20,440/20,440 valid rows agree within 0.0011; rates may be rounded |
| utilization | Capacity bounds | PASS | capacity>0 for all rows: True; occupied units within 0..capacity: True |
| utilization | Cancelled bookings do not exceed made bookings | PASS | violations: 0 |
| utilization | Summary files created | PASS | Workspace, hourly, and weekday summaries saved |
| customer_usage | Unique nonblank booking IDs | INFO | 14,764 |
| facility_usage | Booking-ID cross-file links | PASS | All nonblank facility-log booking IDs match customer usage IDs |
| facility_usage | Reported facility issues | INFO | 552 rows flagged as issue_reported=1 |
| facility_usage | Availability-rate range | PASS | 0 nonmissing values outside 0..1; formula/meaning not assumed by this script |
| inventory | Unavailable quantity formula | PASS | 372/372 rows satisfy unavailable = total - working |
| inventory | Inventory quantity bounds | PASS | 0 rows have invalid quantity bounds |
| feedback | Booking-ID cross-file links | PASS | 0 nonblank feedback booking IDs do not match customer usage IDs |
| feedback | Satisfaction-rating range | PASS | 0 nonmissing ratings outside 1..5 |

## Important interpretation notes
- facility_availability_rate is summarized only as a supplied field. Its calculation formula has not been validated, so do not use it as a verified target or ratio yet.
- recommended_action is a supplied field, not ground truth. It should be checked against stock, minimum levels, working/damaged quantities, demand, and maintenance status before being used as a label.
- Any file marked `Synthetic` must be described as synthetic demonstration data, not actual coworking-hub operations.
- The original utilization file has no `data_origin` column; its provenance is not established by this script.
- Correlation or descriptive patterns do not prove causes or guarantee higher revenue.
- Do not train until the validation warnings and intended target definition are reviewed.

## Output files
- `validation_checks.csv` — all validation checks
- `workspace_utilization_summary.csv` — summary by workspace type
- `hourly_utilization_summary.csv` — summary by hour
- `weekday_utilization_summary.csv` — summary by day of week
- `booking_status_summary.csv` — customer booking status counts
- `facility_issue_summary.csv` — issue rate by facility category
- `inventory_action_summary.csv` — supplied inventory action counts
- `feedback_sentiment_summary.csv` — feedback counts and mean rating by sentiment
