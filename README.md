# Customer Churn & Revenue-Risk Intelligence Platform

> Predicts per-account churn **30 days early** and surfaces a ranked **revenue-at-risk register** — turning retention from a reactive cost centre into a forward-looking pipeline.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ensemble-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

---

## The Problem
Banks and SaaS businesses lose **20–30% of revenue to preventable churn**, and a 5% retention lift can raise profit 25%+. The pain is **timing**: teams find out a customer left *after* they leave.

## The Architecture
- **RFM feature engineering** (Recency / Frequency / Monetary) from a raw transaction log.
- **Ensemble** — XGBoost (auto-fallback to scikit-learn GradientBoosting) **+** Logistic Regression.
- **Threshold tuning** on the precision-recall curve to balance recall vs. false-positive outreach cost.
- Outputs a ranked **revenue-at-risk register** (`churn_probability × annual_value`).

## The Result
On synthetic data the ensemble scores **ROC-AUC ≈ 0.82 / PR-AUC ≈ 0.85** and emits a register ranking every account by revenue at risk — the highest-value risks first.

## Quickstart
```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows; use .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
python src/generate_data.py    # synthetic transactions + labels
python src/train.py            # train ensemble + tune threshold -> model.joblib
python src/score.py            # -> revenue_at_risk_register.csv
```

## Sample Output
```
Model:      GradientBoosting + LogisticRegression ensemble
ROC-AUC:    0.824 | PR-AUC: 0.853 | Threshold: 0.550
customer_id  churn_probability  annual_value  revenue_at_risk    flag
        651             0.8445       7507.02          6339.68 AT_RISK
       1350             0.5588       9632.06          5382.40 AT_RISK
```

## Structure
```
src/generate_data.py  # synthetic data (swap for your real transactions)
src/features.py       # RFM feature engineering
src/train.py          # ensemble + PR-threshold tuning
src/score.py          # revenue-at-risk register
```

> **Note:** ships with a synthetic data generator so it runs out of the box. Replace `generate_data.py` (or drop your real `data/transactions.csv` + `data/labels.csv`) to run on actual data.

## License
MIT — © 2026 Gaurav Warke
