# 📊 Telecom Customer Churn Intelligence

An end-to-end **Telecom Customer Churn Analytics and Machine Learning** web application built with **Python, Scikit-learn, XGBoost, Plotly, and Streamlit**. It helps telecom teams understand why customers churn, measure recurring revenue exposure, compare five machine learning models, score individual customers, and run bulk churn predictions on uploaded CSV datasets.

---

## 🎯 Key Features & Dashboard Sections

The Streamlit dashboard is organized into **8 clear sections**:

1. **Executive Overview** — High-level KPI cards (Total Customers, Churned Customers, Churn Rate, Monthly Revenue, Churned Revenue), executive takeaway, and contract/tenure churn charts.
2. **Churn Analysis** — Interactive churn-rate comparisons across Contract Type, Internet Service, Payment Method, and Technical Support, plus top-driver summaries.
3. **Customer Segmentation** — Lifecycle (`TenureGroup`) and monthly spend (`ChargeBand`) segmentation with profile counts (new, loyal, senior, without tech support).
4. **Revenue Impact** — Recurring monthly and annualized revenue exposure across retained vs. churned accounts and contract types.
5. **Individual Customer Prediction** — Score any single customer using any of the five trained models to inspect Churn Probability, Predicted Churn Status (`Yes`/`No`), Risk Category (`Low`/`Medium`/`High`), Estimated Monthly Revenue at Risk, Risk Signals, and Retention Actions.
6. **CSV Upload & Bulk Prediction** — Upload a new CSV dataset (**with or without a `Churn` column**) to validate schema and data integrity, run predictions with the selected trained ML model, view KPI cards and interactive risk distribution charts, inspect per-customer predictions, and download the complete results CSV.
7. **ML Model Comparison** — Actual test-set evaluation metrics (Accuracy, Precision, Recall, F1 Score, ROC-AUC), best-model selection by ROC-AUC, interactive ROC curves, confusion matrices, and feature importance charts where supported.
8. **Business Recommendations** — Data-driven retention strategies, prioritized action playbook, and filtered dataset export.

---

## 🚦 Churn Risk Categories

| Churn Probability | Risk Category | Recommended Focus |
|---|---|---|
| Below 40% (`< 40%`) | 🟢 **Low** | Normal engagement and loyalty perks |
| 40% to 69% (`40% – 69%`) | 🟠 **Medium** | Proactive retention campaign and plan check |
| 70% and above (`≥ 70%`) | 🔴 **High** | Immediate personalized retention outreach |

---

## 🤖 Machine Learning Models Evaluated

All five classifiers are trained and evaluated on the identical stratified 80/20 train-test split (`random_state=42`) using consistent preprocessing and leakage-free `StandardScaler` fitting on training numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`, `AvgMonthlySpend`):

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** *(Best by ROC-AUC)* | 0.8131 | 0.6926 | 0.5283 | 0.5994 | **0.8479** |
| **XGBoost** | 0.7960 | 0.6431 | 0.5148 | 0.5719 | 0.8398 |
| **Random Forest** | 0.7953 | 0.6458 | 0.5013 | 0.5645 | 0.8380 |
| **Decision Tree** | 0.7832 | 0.6091 | 0.5040 | 0.5516 | 0.8053 |
| **Support Vector Machine (SVM)** | 0.8017 | 0.6768 | 0.4798 | 0.5615 | 0.7698 |

---

## 📂 CSV Upload Requirements (Bulk Prediction)

To use **Section 6: CSV Upload & Bulk Prediction**, upload a `.csv` file containing the 19 required customer feature columns:

- **Profile & Services:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
- **Contract & Billing:** `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
- **Optional Columns:**
  - `customerID` (included in output results if present)
  - `Churn` (never required; excluded from prediction inputs if present)

Sample CSV templates (both without `Churn` and with `Churn`) can be downloaded directly inside the **CSV Upload & Bulk Prediction** tab.

---

## 🛠️ Tech Stack

- **Language:** Python 3.11+
- **Web App:** Streamlit
- **Data & Numerics:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Visualization:** Plotly, Matplotlib, Seaborn

---

## ⚙️ Installation & Running the Project

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train and evaluate all five ML models (generates saved artifacts and charts):**
   ```bash
   python model.py
   ```

3. **Launch the Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```

---

## 📁 Project Structure

```text
telecom-customer-churn-intelligence-main/
├── app.py                   # 8-section Streamlit dashboard & bulk CSV predictor
├── model.py                 # 5-model training, evaluation, and artifact export
├── preprocess.py            # Shared cleaning, encoding, validation, and scaling
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation
├── .streamlit/
│   └── config.toml          # Navy & blue light UI theme configuration
├── data/
│   └── telecom_churn.csv    # Telecom customer churn dataset
├── models/
│   ├── model.pkl            # Best model (Logistic Regression)
│   ├── all_models.pkl       # All 5 trained models + evaluation metadata
│   ├── scaler.pkl           # StandardScaler fitted on training numeric features
│   └── columns.pkl          # Training feature column order
└── outputs/
    ├── model_results.csv    # Actual test-set evaluation metrics table
    ├── model_comparison.png # Accuracy vs ROC-AUC chart
    ├── roc_curve.png        # Multi-model ROC curves
    ├── confusion_matrix.png # Best model confusion matrix
    └── feature_importance.png # Top churn drivers plot
```
