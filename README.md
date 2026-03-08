# Customer Churn Prediction — Telco Dataset

## Overview

Built a machine learning pipeline to predict customer churn for a telecom company, enabling proactive retention strategies. Analyzed **7,043 customer records** across 21 features, engineered new features, and compared three classification models.

---

## Key Results

| Model | Cross-Val AUC | Test AUC | Test F1 |
|-------|:---:|:---:|:---:|
| **Logistic Regression** | **0.756 ± 0.012** | **0.738** | **0.531** |
| Random Forest | 0.743 ± 0.014 | 0.715 | 0.487 |
| Gradient Boosting | 0.731 ± 0.015 | 0.717 | 0.396 |

---

## Business Insights

- **New customers (< 12 months)** churn at 38% — highest risk segment
- **Contract type** is the strongest predictor: month-to-month customers churn 3× more than annual
- **Fiber optic** users show elevated churn, suggesting potential service quality issues
- Customers with **protection services** (security, backup, tech support) are significantly less likely to leave

---

## Feature Engineering

Created 5 new features to improve model performance:

- `tenure_group` — bucketed tenure for non-linear capture
- `avg_monthly_spend` — spending consistency metric
- `num_services` — total services subscribed (engagement proxy)
- `has_protection` — binary flag for any protection service
- `high_value` — top 25% spenders flag

---

## Tech Stack

- **Python** — Pandas, NumPy, Scikit-learn
- **Visualization** — Matplotlib, Seaborn
- **Models** — Logistic Regression, Random Forest, Gradient Boosting

## Dataset

Telco Customer Churn — 7,043 customers with demographics, services, billing, and churn labels.

> **Source:** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## How to Run

```bash
git clone https://github.com/PoojaChavanPatil/customer-churn-prediction.git
cd customer-churn-prediction
pip install pandas numpy scikit-learn matplotlib seaborn
python customer_churn_prediction.py
```

## Author

**Pooja Chavanpatil** — MS in Statistical Data Science, San Francisco State University
