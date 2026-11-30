from pathlib import Path
import pandas as pd
import numpy as np
base=Path(__file__).resolve().parent
out=base/'model4_business_audit_output'; out.mkdir(exist_ok=True)
inv=pd.read_csv(base/'facility_inventory_maintenance.csv')
usage=pd.read_csv(base/'facility_usage_log.csv')
customer=pd.read_csv(base/'customer_workspace_usage.csv')
feedback=pd.read_csv(base/'customer_feedback.csv')
util=pd.read_csv(base/'4_workspace_utilization_dataset.csv')
checks=[]
def add(area,check,status,details): checks.append({'area':area,'check':check,'status':status,'details':str(details)})
# Missingness for useful modeling fields
for name,df,cols in [
 ('customer_usage',customer,['booking_status','workspace_type','start_hour','duration_hours','advance_booking_days','membership_type','customer_rating','preferred_workspace_type','customer_segment']),
 ('facility_usage',usage,['facility_category','usage_hour','usage_count','facility_availability_rate','facility_issue_reported','issue_severity']),
 ('inventory',inv,['stock_quantity','minimum_stock_level','reorder_quantity','maintenance_status','condition_status','recommended_action','avg_daily_demand_30d']),
 ('feedback',feedback,['feedback_category','sentiment','satisfaction_rating','requested_improvement'])]:
 for c in cols:
  if c in df:
   n=int(df[c].isna().sum()); pct=round(100*n/len(df),2)
   add(name,f'Missingness: {c}','INFO',f'{n}/{len(df)} missing ({pct}%)')
# latest snapshot per facility
inv['record_date_parsed']=pd.to_datetime(inv['record_date'],errors='coerce')
latest=inv.sort_values('record_date_parsed').groupby('facility_id',dropna=False).tail(1).copy()
add('inventory','Latest snapshot coverage','INFO',f'{len(latest)} latest records for {latest.facility_id.nunique()} facility IDs; snapshot dates {inv.record_date_parsed.min().date()} to {inv.record_date_parsed.max().date()}')
# stock-related checks only where values known
stock_known=latest['stock_quantity'].notna() & latest['minimum_stock_level'].notna()
low=latest.loc[stock_known & (latest.stock_quantity < latest.minimum_stock_level)]
add('inventory','Latest snapshot stock below minimum','INFO',f'{len(low)} records with both stock values available; do not infer restock for missing stock values')
# maintenance statuses vs actions; audit only, not truth labels
maint=latest['maintenance_status'].fillna('').astype(str).str.lower()
action=latest['recommended_action'].fillna('').astype(str).str.lower()
for status in ['overdue','due soon','under repair','out of service']:
 mask=maint.eq(status)
 if mask.any():
  add('inventory',f'Action distribution when maintenance_status={status}','INFO',latest.loc[mask,'recommended_action'].fillna('(missing)').value_counts().to_dict())
# basic potential rule conflicts
mask=latest['recommended_action'].astype(str).str.lower().eq('restock')
if mask.any():
 add('inventory','Review supplied Restock actions','INFO',latest.loc[mask,['facility_id','facility_name','stock_quantity','minimum_stock_level','reorder_quantity','recommended_action']].to_dict('records'))
mask=latest['recommended_action'].astype(str).str.lower().eq('no additional purchase')
if mask.any():
 add('inventory','Review supplied No Additional Purchase actions','INFO',f'{int(mask.sum())} latest records; {int((latest.loc[mask,"stock_quantity"].isna() | latest.loc[mask,"minimum_stock_level"].isna()).sum())} have missing stock or minimum-stock values')
# facility availability rate formula candidates, report discrepancies only, don't choose formula
valid=usage['facility_availability_rate'].notna()
add('facility_usage','Availability rate nonmissing coverage','INFO',f'{int(valid.sum())}/{len(usage)} values available; formula is undocumented and remains unverified')
# issue summaries
if {'facility_category','facility_issue_reported'}.issubset(usage.columns):
 fs=usage.groupby('facility_category',dropna=False).agg(records=('facility_issue_reported','size'),issue_records=('facility_issue_reported','sum')).reset_index()
 fs['issue_rate_pct']=(fs.issue_records/fs.records*100).round(2)
 fs.to_csv(out/'facility_issue_rate_by_category.csv',index=False)
# utilization summaries
if {'workspace_type','utilization_rate'}.issubset(util.columns):
 util.groupby('workspace_type').agg(records=('utilization_rate','size'),mean_utilization=('utilization_rate','mean'),median_utilization=('utilization_rate','median')).reset_index().assign(mean_utilization_pct=lambda d:(d.mean_utilization*100).round(2),median_utilization_pct=lambda d:(d.median_utilization*100).round(2)).to_csv(out/'workspace_utilization_summary.csv',index=False)
if {'hour','utilization_rate'}.issubset(util.columns):
 util.groupby('hour').agg(records=('utilization_rate','size'),mean_utilization=('utilization_rate','mean')).reset_index().assign(mean_utilization_pct=lambda d:(d.mean_utilization*100).round(2)).to_csv(out/'hourly_utilization_summary.csv',index=False)
# customer and feedback summaries
if 'booking_status' in customer:
 customer.booking_status.value_counts(dropna=False).rename_axis('booking_status').reset_index(name='records').to_csv(out/'booking_status_counts.csv',index=False)
if {'feedback_category','satisfaction_rating','sentiment'}.issubset(feedback.columns):
 feedback.groupby('feedback_category',dropna=False).agg(records=('satisfaction_rating','count'),mean_rating=('satisfaction_rating','mean'),negative_count=('sentiment',lambda x:(x=='Negative').sum())).reset_index().assign(mean_rating=lambda d:d.mean_rating.round(2)).to_csv(out/'feedback_category_summary.csv',index=False)
# checks csv
pd.DataFrame(checks).to_csv(out/'business_rule_audit.csv',index=False)
# readable report
lines=['# Model 4 — Business-Rule Audit','', 'This audit is diagnostic only. It does not train a model, modify source CSVs, or treat supplied recommended_action values as ground truth. All source datasets explicitly marked Synthetic remain synthetic demonstration data.','',f'Inventory records: {len(inv)}; latest snapshot rows selected: {len(latest)}; facility IDs: {latest.facility_id.nunique()}.','', '## Main findings','', '- The inventory file contains repeated snapshots. For action-rule review, the audit uses the latest parseable record per facility, rather than treating every monthly snapshot as a separate facility.','- Stock and minimum-stock values are missing for some facilities. A missing value is not evidence that stock is low or adequate.','- Maintenance status and recommended_action are compared for review, not used as validated labels.','- The facility_availability_rate field is in range per the first report, but its formula is still undocumented; do not train on it as a target yet.','- Missingness is listed column-by-column in business_rule_audit.csv so we can decide how to handle each field before modeling.','', '## Audit rows','', '| Area | Check | Status | Details |','|---|---|---|---|']
for r in checks:
 detail=str(r['details']).replace('|','\\|').replace('\n',' ')
 if len(detail)>240: detail=detail[:237]+'...'
 lines.append(f"| {r['area']} | {r['check']} | {r['status']} | {detail} |")
(out/'model4_business_rule_audit_report.md').write_text('\n'.join(lines),encoding='utf-8')
print('Created:',out)
print('Inventory rows:',len(inv),'latest snapshots:',len(latest),'facilities:',latest.facility_id.nunique())
print('Missing stock/minimum among latest:',int((latest.stock_quantity.isna() | latest.minimum_stock_level.isna()).sum()))
print('Outputs:',*[p.name for p in sorted(out.iterdir())],sep='\n- ')
