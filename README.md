# Creative Co-Working Hub — Analytics & Machine Learning Pipeline

An end-to-end data analytics and predictive modeling platform designed to optimize co-working hub operations, enhance member retention, streamline facility resource allocation, and predict booking dynamics.

---

## 📌 Project Architecture & Models

The repository consists of four core analytical and machine learning pillars, orchestrated via an automated pipeline runner:

```
├── 1. Customer Segmentation (Unsupervised ML)
├── 2. Membership Recommendation (Supervised Classification)
├── 3. Booking Cancellation Prediction (Binary Classification)
└── 4. Facility & Workspace Analytics (Modules A–E + ML Regression)
```

### 1. Model 1: Customer Segmentation (`model1_customer_segmentation.py`)
- **Technique**: K-Means Clustering + Principal Component Analysis (PCA).
- **Purpose**: Groups members based on behavioral attributes (visit frequency, dwell time, workspace preferences, spending habits).
- **Outputs**:
  - `models_ml/customer_segmentation/cluster_profiles.csv`
  - `models_ml/customer_segmentation/cluster_visualization.png`
  - `models_ml/customer_segmentation/m1_clusters_pca.png`
  - Trained model & pipeline: `customer_segmentation_pipeline.joblib`

### 2. Model 2: Membership Recommendation System (`model2_membership_recommendation.py`)
- **Technique**: Multi-class classification (Random Forest, Decision Tree, Logistic Regression).
- **Purpose**: Predicts and recommends the best-fit membership tier (e.g., Hot Desk, Dedicated Desk, Private Office) according to customer usage patterns.
- **Outputs**:
  - `models_ml/membership_recommendation/all_customer_membership_recommendations.csv`
  - `models_ml/membership_recommendation/membership_confusion_matrix.png`
  - `models_ml/membership_recommendation/membership_model_comparison.png`
  - Pipeline: `membership_recommendation_pipeline.joblib`

### 3. Model 3: Booking Cancellation Prediction (`model3_booking_cancellation.py`)
- **Technique**: Binary Classification (Random Forest & HistGradientBoosting with class weight balancing).
- **Purpose**: Forecasts booking cancellation probability to minimize no-show revenue leakage and optimize overbooking buffers.
- **Outputs**:
  - `models_ml/booking_cancellation/booking_prediction_results.csv`
  - `models_ml/booking_cancellation/confusion_matrix.png`
  - `models_ml/booking_cancellation/feature_importance.png`
  - Trained model: `booking_cancellation_model.joblib`

### 4. Model 4: Workspace Utilization & Facility Analytics
Comprehensive multi-module business analytics and regression modeling:
- **`model4_facility_workspace_analytics.py` (Modules A–E)**:
  - **Module A**: Facility Usage Analysis — Usage bands (High/Medium/Low), peak hourly and weekday demand.
  - **Module B**: Feedback & Issue Analysis — Cross-tabulation of issue types (Wi-Fi, AC, Noise) vs. member satisfaction.
  - **Module C**: Workspace Occupancy — Peak vs. quiet period tracking, space type capacity analysis.
  - **Module D**: Inventory & Supply Optimization — Safety stock monitoring, consumable replenishment alerts, maintenance requirements.
  - **Module E**: Financial Impact & ROI — Revenue protection estimates and operational cost-benefit trade-offs.
- **`model4a_workspace_utilization_ml.py`**:
  - Supervised regression model (Random Forest Regressor) predicting occupancy rates.
  - Outputs feature importances, actual vs. predicted plots, and metrics summary.
- **Auditing & Data Validation**:
  - `model4_data_validation.py`
  - `model4_business_rule_audit.py`

---

## 📂 Repository Structure

```
.
├── 1_customer_segmentation_dataset.csv
├── 2_membership_recommendation_dataset.csv
├── 4_workspace_utilization_dataset.csv
├── customer_feedback.csv
├── customer_workspace_usage.csv
├── data_dictionary.csv
├── facility_inventory_maintenance.csv
├── facility_usage_log.csv
├── members.csv
├── workspace_bookings.csv
├── workspace_bookings_v2.csv
│
├── model1_customer_segmentation.py
├── model2_membership_recommendation.py
├── model3_booking_cancellation.py
├── model4_facility_workspace_analytics.py
├── model4_workspace_business_analysis.py
├── model4a_workspace_utilization_ml.py
├── model4_data_validation.py
├── model4_business_rule_audit.py
├── inspect_model4_targets.py
├── run_project_pipeline.py
│
├── model4_analysis_output/
├── model4_business_audit_output/
├── model4_comprehensive_output/
├── model4_ml_output/
├── model4_validation_output/
├── models_ml/
│   ├── booking_cancellation/
│   ├── customer_segmentation/
│   └── membership_recommendation/
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Setup & Execution

### 1. Environment Installation
```bash
# Clone the repository
git clone https://github.com/Shaheenafathima/coworking_hub_sideB.git
cd coworking_hub_sideB

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Running the Complete Pipeline
Execute all models sequentially using the master runner:
```bash
python run_project_pipeline.py --model all
```

Or execute specific models individually:
```bash
python run_project_pipeline.py --model 1    # Customer Segmentation
python run_project_pipeline.py --model 2    # Membership Recommendation
python run_project_pipeline.py --model 3    # Booking Cancellation
python run_project_pipeline.py --model 4    # Workspace & Facility Analytics
python run_project_pipeline.py --model 4a   # Workspace Utilization ML Regressor
```

---

## 📊 Summary of Outputs

- **Reports & Summaries**: Generated markdown audits in `model4_comprehensive_output/`, `model4_analysis_output/`, and `model4_validation_output/`.
- **Visualizations**: High-resolution charts for cluster distributions, feature importances, confusion matrices, and hourly utilization curves.
- **Trained Models**: Saved scikit-learn models and pipelines serialized via `joblib` in `models_ml/`.
