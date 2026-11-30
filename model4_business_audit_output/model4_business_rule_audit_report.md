# Model 4 — Business-Rule Audit

This audit is diagnostic only. It does not train a model, modify source CSVs, or treat supplied recommended_action values as ground truth. All source datasets explicitly marked Synthetic remain synthetic demonstration data.

Inventory records: 372; latest snapshot rows selected: 31; facility IDs: 31.

## Main findings

- The inventory file contains repeated snapshots. For action-rule review, the audit uses the latest parseable record per facility, rather than treating every monthly snapshot as a separate facility.
- Stock and minimum-stock values are missing for some facilities. A missing value is not evidence that stock is low or adequate.
- Maintenance status and recommended_action are compared for review, not used as validated labels.
- The facility_availability_rate field is in range per the first report, but its formula is still undocumented; do not train on it as a target yet.
- Missingness is listed column-by-column in business_rule_audit.csv so we can decide how to handle each field before modeling.

## Audit rows

| Area | Check | Status | Details |
|---|---|---|---|
| customer_usage | Missingness: booking_status | INFO | 0/14764 missing (0.0%) |
| customer_usage | Missingness: workspace_type | INFO | 0/14764 missing (0.0%) |
| customer_usage | Missingness: start_hour | INFO | 0/14764 missing (0.0%) |
| customer_usage | Missingness: duration_hours | INFO | 0/14764 missing (0.0%) |
| customer_usage | Missingness: advance_booking_days | INFO | 0/14764 missing (0.0%) |
| customer_usage | Missingness: membership_type | INFO | 0/14764 missing (0.0%) |
| customer_usage | Missingness: customer_rating | INFO | 6582/14764 missing (44.58%) |
| customer_usage | Missingness: preferred_workspace_type | INFO | 0/14764 missing (0.0%) |
| customer_usage | Missingness: customer_segment | INFO | 0/14764 missing (0.0%) |
| facility_usage | Missingness: facility_category | INFO | 0/13131 missing (0.0%) |
| facility_usage | Missingness: usage_hour | INFO | 0/13131 missing (0.0%) |
| facility_usage | Missingness: usage_count | INFO | 0/13131 missing (0.0%) |
| facility_usage | Missingness: facility_availability_rate | INFO | 237/13131 missing (1.8%) |
| facility_usage | Missingness: facility_issue_reported | INFO | 0/13131 missing (0.0%) |
| facility_usage | Missingness: issue_severity | INFO | 12579/13131 missing (95.8%) |
| inventory | Missingness: stock_quantity | INFO | 324/372 missing (87.1%) |
| inventory | Missingness: minimum_stock_level | INFO | 324/372 missing (87.1%) |
| inventory | Missingness: reorder_quantity | INFO | 0/372 missing (0.0%) |
| inventory | Missingness: maintenance_status | INFO | 48/372 missing (12.9%) |
| inventory | Missingness: condition_status | INFO | 0/372 missing (0.0%) |
| inventory | Missingness: recommended_action | INFO | 0/372 missing (0.0%) |
| inventory | Missingness: avg_daily_demand_30d | INFO | 324/372 missing (87.1%) |
| feedback | Missingness: feedback_category | INFO | 0/3400 missing (0.0%) |
| feedback | Missingness: sentiment | INFO | 0/3400 missing (0.0%) |
| feedback | Missingness: satisfaction_rating | INFO | 0/3400 missing (0.0%) |
| feedback | Missingness: requested_improvement | INFO | 865/3400 missing (25.44%) |
| inventory | Latest snapshot coverage | INFO | 31 latest records for 31 facility IDs; snapshot dates 2025-10-31 to 2026-09-30 |
| inventory | Latest snapshot stock below minimum | INFO | 0 records with both stock values available; do not infer restock for missing stock values |
| inventory | Action distribution when maintenance_status=overdue | INFO | {'Schedule Maintenance': 3} |
| inventory | Action distribution when maintenance_status=due soon | INFO | {'Schedule Maintenance': 2} |
| inventory | Action distribution when maintenance_status=under repair | INFO | {'No Action': 1, 'Replace': 1} |
| inventory | Review supplied Restock actions | INFO | [{'facility_id': 'FAC022', 'facility_name': 'Drinking Water Can (20L)', 'stock_quantity': 13.0, 'minimum_stock_level': 12.0, 'reorder_quantity': 36, 'recommended_action': 'Restock'}] |
| inventory | Review supplied No Additional Purchase actions | INFO | 2 latest records; 2 have missing stock or minimum-stock values |
| facility_usage | Availability rate nonmissing coverage | INFO | 12894/13131 values available; formula is undocumented and remains unverified |