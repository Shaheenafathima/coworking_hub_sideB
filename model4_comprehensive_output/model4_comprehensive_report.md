# Model 4: Workspace Utilization, Facility Demand & Cost Analysis Report
*Creative Co-working Hub System — Official Executive Analysis*
*Generated on: 2026-10-21 23:37:52*

---

## 1. Executive Summary
This report documents the implementation and results of **Model 4 (Workspace Utilization, Facility Demand & Cost Management System)**
for the Creative Co-working Hub MCA project. Model 4 integrates operational telemetry across five core datasets:
facility usage logs, workspace occupancy metrics, inventory snapshots, customer feedback, and booking records.

### Key High-Level Findings:
1. **Facility Usage (Module A):** Evaluated all 31 facilities. Core Internet, Furniture, and Power sockets capture heavy demand (top asset: Wi-Fi Open Floor with 5,276 uses), while specialized Meeting Room projectors exhibit moderate usage (20% to 35.4% true utilization).
2. **Diagnostic Reasons (Module B):** Distinguishes verified operational defects (hardware downtime, paper shortages, defective water units) from customer sentiment hypotheses.
3. **Occupancy Dynamics (Module C):** The hub experiences strong congestion risk between 11:00 AM and 03:00 PM (averaging >70% occupancy), while 42 schedule periods qualify as quiet slots (<= 30% occupancy).
4. **Inventory Health (Module D):** Consumables are strictly separated from durable assets. Drinking Water Cans are flagged below safety cover, while durable assets require prioritized servicing rather than replacement.
5. **Financial Optimization (Module E):** A Repair-First strategy avoids unnecessary replacement capex by 55% (saving INR 40,700), while monetizing 10% of quiet-period capacity yields an estimated incremental annual revenue of INR 195,948.

---

## 2. Module A — Facility Usage & Utilization Analysis

### Utilization Calculation Methodology
- **Calculable Facilities (Meeting Room Projectors FAC024-FAC031):**
  $$\text{Available Opportunities} = \text{Unique completed bookings for corresponding room}$$
  $$\text{Used Opportunities} = \text{Completed bookings where projector was recorded as used}$$
  $$\text{Unused Opportunities} = \text{Available Opportunities} - \text{Used Opportunities}$$
  $$\text{Utilization \%} = \frac{\text{Used Opportunities}}{\text{Available Opportunities}} \times 100$$
  $$\text{Non-Utilization \%} = \frac{\text{Unused Opportunities}}{\text{Available Opportunities}} \times 100$$
  $$\text{Utilization \%} + \text{Non-Utilization \%} = 100.0\%$$
- **Pooled Shared Facilities (FAC001-FAC023):** Marked as `Not calculable — availability data missing` because continuous slot availability and unexercised booking records are unrecorded at the asset level.

### Complete 31-Facility Audit Table
| ID | Facility Name | Category | Workspace | Uses | Duration | Class | Avail Opps | Used Opps | Unused Opps | Util % | Non-Util % | Limitation / Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `FAC026` | **Projector / Display - MR03** | Other | Meeting Room | 45 | 4,560 min | Moderately Used | 127 | 45 | 82 | **35.43%** | 64.57% | Valid calculation |
| `FAC027` | **Projector / Display - MR04** | Other | Meeting Room | 39 | 4,560 min | Low-Used | 113 | 39 | 74 | **34.51%** | 65.49% | Valid calculation |
| `FAC024` | **Projector / Display - MR01** | Other | Meeting Room | 36 | 23,430 min | Low-Used | 107 | 36 | 71 | **33.64%** | 66.36% | Valid calculation |
| `FAC028` | **Projector / Display - MR05** | Other | Meeting Room | 40 | 53,610 min | Moderately Used | 122 | 40 | 82 | **32.79%** | 67.21% | Valid calculation |
| `FAC029` | **Projector / Display - MR06** | Other | Meeting Room | 34 | 16,230 min | Low-Used | 106 | 34 | 72 | **32.08%** | 67.92% | Valid calculation |
| `FAC031` | **Projector / Display - MR08** | Other | Meeting Room | 30 | 22,680 min | Low-Used | 105 | 30 | 75 | **28.57%** | 71.43% | Valid calculation |
| `FAC030` | **Projector / Display - MR07** | Other | Meeting Room | 28 | 12,210 min | Low-Used | 124 | 28 | 96 | **22.58%** | 77.42% | Valid calculation |
| `FAC025` | **Projector / Display - MR02** | Other | Meeting Room | 25 | 18,930 min | Low-Used | 125 | 25 | 100 | **20.00%** | 80.00% | Valid calculation |
| `FAC009` | **Wi-Fi Access Point - Open Floor** | Internet | Hot Desk | 5,276 | 813,300 min | Highly Used | N/A | 5,276 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC015` | **Power Sockets - Open Floor** | Electrical | Dedicated Desk | 2,169 | 194,505 min | Highly Used | N/A | 2,169 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC021` | **Water Dispenser** | Drinking Water | Hot Desk | 2,151 | 9,600 min | Highly Used | N/A | 2,151 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC012` | **Printer / Scanner / Photocopier** | Printing | Dedicated Desk | 2,026 | 119,820 min | Highly Used | N/A | 2,026 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC010` | **Wi-Fi Access Point - Meeting & Cabin** | Internet | Cabin | 1,217 | 132,660 min | Highly Used | N/A | 1,217 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC018` | **Air Conditioner - Open Floor** | Climate Control | Hot Desk | 1,098 | 372,150 min | Highly Used | N/A | 1,098 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC002` | **Hot Desk Ergonomic Chair** | Furniture | Hot Desk | 691 | 373,920 min | Highly Used | N/A | 691 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC003` | **Dedicated Desk** | Furniture | Dedicated Desk | 687 | 245,220 min | Highly Used | N/A | 687 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC001` | **Hot Desk Table** | Furniture | Hot Desk | 679 | 232,950 min | Highly Used | N/A | 679 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC004` | **Dedicated Desk Ergonomic Chair** | Furniture | Dedicated Desk | 678 | 227,520 min | Highly Used | N/A | 678 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC016` | **Power Sockets - Meeting & Cabin** | Electrical | Cabin | 543 | 47,045 min | Moderately Used | N/A | 543 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC023` | **Locker** | Other | Hot Desk | 456 | 164,190 min | Moderately Used | N/A | 456 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC011` | **Internet Router / Core Switch** | Internet | Hot Desk | 397 | 116,070 min | Moderately Used | N/A | 397 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC019` | **Air Conditioner - Meeting & Cabin** | Climate Control | Cabin | 275 | 91,770 min | Moderately Used | N/A | 275 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC008` | **Cabin Ergonomic Chair** | Furniture | Cabin | 225 | 67,410 min | Moderately Used | N/A | 225 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC017` | **Charging Cable / Adapter** | Electrical | Hot Desk | 208 | 0 min | Moderately Used | N/A | 208 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC007` | **Cabin Desk** | Furniture | Cabin | 194 | 52,230 min | Moderately Used | N/A | 194 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC006` | **Meeting Room Chair** | Furniture | Meeting Room | 136 | 69,600 min | Moderately Used | N/A | 136 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC005` | **Meeting Room Table** | Furniture | Meeting Room | 94 | 8,760 min | Moderately Used | N/A | 94 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC014` | **Printer Toner Cartridge** | Printing | Common / Pooled Facility | 0 | 1,680 min | Low-Used | N/A | 0 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC013` | **Printer Paper (A4 ream)** | Printing | Common / Pooled Facility | 0 | 18,480 min | Low-Used | N/A | 0 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC020` | **Ventilation / Exhaust Fan** | Climate Control | Common / Pooled Facility | 0 | 5,880 min | Low-Used | N/A | 0 | N/A | *Not calculable* | N/A | Availability data missing |
| `FAC022` | **Drinking Water Can (20L)** | Drinking Water | Common / Pooled Facility | 0 | 62,160 min | Low-Used | N/A | 0 | N/A | *Not calculable* | N/A | Availability data missing |

### Usage Classification Summary
- **Highly Used (>= 545 uses):** 10 facilities
- **Moderately Used (40 to 544 uses):** 11 facilities
- **Low-Used (< 40 uses):** 10 facilities (includes 4 unlogged consumable/fan items)

---

## 3. Module B — Diagnostic Reasons for Facility Usage
Distinguishing verified operational defects from customer sentiment hypotheses:

| Facility Name | Classification | Primary Diagnostic Explanation | Recorded Evidence | Classification of Proof |
|---|---|---|---|---|
| **Hot Desk Table** | Highly Used | High organic demand and strong satisfaction; essential hub facility | High logged uses (679) and positive feedback | *Possible Explanation (Hypothesis)* |
| **Hot Desk Ergonomic Chair** | Highly Used | Core essential facility with heavy wear-and-tear leading to frequent issue reports (Broken) | High total uses (691) with 84 issues logged | *Possible Explanation (Hypothesis)* |
| **Dedicated Desk** | Highly Used | High organic demand and strong satisfaction; essential hub facility | High logged uses (687) and positive feedback | *Possible Explanation (Hypothesis)* |
| **Dedicated Desk Ergonomic Chair** | Highly Used | High organic demand and strong satisfaction; essential hub facility | High logged uses (678) and positive feedback | *Possible Explanation (Hypothesis)* |
| **Meeting Room Table** | Moderately Used | Healthy balanced utilization matching typical member workflow | Consistent logs with normal satisfaction ratings | *Possible Explanation (Hypothesis)* |
| **Meeting Room Chair** | Moderately Used | Steady baseline demand, dampened by occasional issues (Broken) | 11 reported issues recorded | *Possible Explanation (Hypothesis)* |
| **Cabin Desk** | Moderately Used | Healthy balanced utilization matching typical member workflow | Consistent logs with normal satisfaction ratings | *Possible Explanation (Hypothesis)* |
| **Cabin Ergonomic Chair** | Moderately Used | Healthy balanced utilization matching typical member workflow | Consistent logs with normal satisfaction ratings | *Possible Explanation (Hypothesis)* |
| **Wi-Fi Access Point - Open Floor** | Highly Used | High organic demand and strong satisfaction; essential hub facility | High logged uses (5276) and positive feedback | *Possible Explanation (Hypothesis)* |
| **Wi-Fi Access Point - Meeting & Cabin** | Highly Used | High organic demand and strong satisfaction; essential hub facility | High logged uses (1217) and positive feedback | *Possible Explanation (Hypothesis)* |

---

## 4. Module C — Workspace Occupancy Analysis

### Occupancy Rate across Workspace Types
| Workspace Type | Average Capacity | Mean Occupied | Mean Unoccupied | Mean Occupancy % | Revenue Generated |
|---|---|---|---|---|---|
| **Cabin** | 12.0 | 3.5 | 8.5 | **29.2%** | INR 322,939 |
| **Dedicated Desk** | 30.0 | 17.8 | 12.2 | **59.3%** | INR 909,285 |
| **Hot Desk** | 40.0 | 17.4 | 22.6 | **43.6%** | INR 267,418 |
| **Meeting Room** | 8.0 | 2.1 | 5.9 | **26.4%** | INR 129,286 |

### Operational Scheduling (Peak vs Quiet Periods)
- **Total Classified Periods:** 98 distinct schedule periods (7 weekdays x 14 operating hours).
- **Peak Periods (>= 70% Occupancy):** 16 periods. Highest congestion occurs Mon-Thu between 11:00 AM and 03:00 PM.
  - *Operational Action:* Enforce meeting room duration caps; open overflow hot desks; apply standard/surge pricing.
- **Quiet Periods (<= 30% Occupancy):** 42 periods. Surplus capacity during early mornings (07:00-09:00) and evenings (after 18:00).
  - *Operational Action:* Introduce off-peak student bundles, flexible evening passes, and community event rentals.

---

## 5. Module D — Inventory & Maintenance Decisions

### Consumable Supplies Audit
| Facility Name | Current Stock | Minimum Required | Days of Cover | Decision & Action |
|---|---|---|---|---|
| **Charging Cable / Adapter** | 23 | 8 | 697.0 days | No purchase needed; 697.0 days of cover available |
| **Printer Paper (A4 ream)** | 30 | 10 | 32.2 days | No purchase needed; 32.2 days of cover available |
| **Printer Toner Cartridge** | 8 | 2 | Demand unrecorded | Stock above minimum; no purchase needed |
| **Drinking Water Can (20L)** | 13 | 12 | 3.1 days | Reorder justified by demand: 3.1 days cover <= 4 lead days |

### Durable Equipment Defect & Maintenance Actions
| Facility Name | Total / Working | Defect / Status | Maintenance Action | Replacement Recommendation |
|---|---|---|---|---|
| **Printer / Scanner / Photocopier** | 3 / 2 | 1 unit(s) unavailable; Currently under repair | Track repair turnaround with vendor | **No - Service / Repair Existing** |
| **Air Conditioner - Meeting & Cabin** | 20 / 19 | 1 unit(s) damaged; Currently under repair | Repair damaged units; replace if repair cost exceeds 60% of replacement (INR 36,000) | **No - Service / Repair Existing** |
| **Projector / Display - MR02** | 1 / 1 | Preventive maintenance overdue | Dispatch maintenance technician immediately | **No - Service / Repair Existing** |
| **Meeting Room Chair** | 64 / 64 | Preventive maintenance overdue | Dispatch maintenance technician immediately | **No - Service / Repair Existing** |
| **Projector / Display - MR08** | 1 / 1 | Preventive maintenance overdue | Dispatch maintenance technician immediately | **No - Service / Repair Existing** |

---

## 6. Module E — Cost and Benefit Recommendations

### Financial Impact Summary
- **Historical Annual Maintenance Incurred:** INR 611,874.00
- **Theoretical Capex for Full Asset Replacement:** INR 74,000.00
- **Actionable Savings via 'Repair-First' SLA (55% saving):** INR 40,700.00
- **Idle Capacity Monetization Potential (10% Off-Peak Capture):** INR 195,947.69
- **Revenue Lost to Booking Cancellations:** INR 0.00

### Strategic Decision Matrix
| Category | Observation | Recommended Strategy | Quantified Impact | Measured Verification |
|---|---|---|---|---|
| **Capital Expenditure Avoidance** | Replacing all 2 currently damaged/unavailable assets would cost INR 74,000. | Establish a Repair-First SLA with certified local vendors for furniture, projectors, and water units. | Potential savings of INR 40,700 (55% saving vs new purchases). | *Track actual invoice amount for repairs vs baseline new-equipment catalog quote.* |
| **Workspace Capacity Monetization** | Average workspace occupancy is 39.6%, leaving significant quiet hours on weekday mornings and weekends. | Introduce off-peak flex passes, student study packages, and evening workshop rentals during quiet slots (07:00-09:00, 18:00-20:00). | Capturing just 10% of idle capacity yields an estimated INR 195,948 in new annual revenue. | *Measure pilot net incremental revenue over 60 days before expanding marketing budget.* |
| **Cancellation & No-Show Recovery** | Booking cancellations accounted for INR 0 in uncollected or refunded booking value. | Implement automated SMS/WhatsApp reminders 3 hours prior and introduce a nominal late-cancellation fee for meeting rooms. | Targeting a 25% reduction in last-minute cancellations recovers approx. INR 0. | *Monitor month-over-month cancellation rate drop on workspace_bookings.* |
| **Facility Asset Repurposing** | Certain dedicated desks and meeting room projectors show low utilization while hot desks experience peak hour crowding. | Reallocate underutilized quiet desks into flexible hot desks or collaboration pods before leasing or purchasing new space. | Avoids leasing additional square footage; zero new capital expense required. | *Measure hot desk turnaway rate drop and member retention rate.* |
| **Preventive Maintenance vs Emergency Repairs** | Annual maintenance expenditure is INR 611,874 across 31 facilities. | Implement scheduled bi-monthly preventive servicing for high-wear categories (HVAC Climate Control and Printers) to avoid emergency surcharge rates. | Reduces high-severity equipment downtime incidents by an estimated 30-40%. | *Audit emergency repair work orders vs scheduled preventive invoices quarterly.* |

---

## 7. Generated Visualizations
The following 5 visualizations were generated and saved in `model4_comprehensive_output/`:
1. `chart_module_a_facility_usage_bands.png` — Horizontal bar chart comparing recorded usage counts across all 31 facilities, sorted highest to lowest.
2. `chart_module_a_projector_utilization.png` — Validated utilization and non-utilization percentage comparison for meeting room projectors (FAC024-FAC031).
3. `chart_module_c_occupancy_peak_quiet.png` — Workspace occupancy curve across operating hours (07:00-20:00) with shaded peak and quiet threshold bands.
4. `chart_module_d_consumables_stock_vs_min.png` — Inventory bar chart comparing recorded stock against minimum required levels for consumable items.
5. `chart_module_b_issues_vs_satisfaction.png` — Diagnostic scatter plot illustrating the relationship between reported issues and customer satisfaction ratings.
