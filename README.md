# Customer Churn & Revenue-Risk Intelligence Platform

> **Scenario — CoralPay (Melbourne B2B payments SaaS, ~2,000 AU SMB merchants).**
> Predicts per-merchant churn early and ranks accounts by **ARR at risk (AUD)**, with a costed retention-campaign business case — so Customer Success knows *who* to save and *why it pays*.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ensemble-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

---

## The Problem
A 5% retention lift can raise profit 25%+. CoralPay's churn shows up *after* a merchant leaves — too late to act. CS needs a ranked, dollar-weighted watchlist, not a raw probability.

## The Architecture
- **Account-level signals**: MRR, plan tier, tenure, monthly transaction volume, support tickets, payment failures, days-since-login.
- **Ensemble** — XGBoost (auto-fallback to scikit-learn GradientBoosting) **+** Logistic Regression.
- **PR-curve threshold tuning** to balance recall vs. false-positive outreach cost.
- **Business layer**: `ARR at risk = MRR × 12 × churn_probability`, then a costed retention case (recoverable ARR vs. campaign cost → ROI).

## The Result (sample run, synthetic AU data)
```
ROC-AUC: 0.748 | PR-AUC: 0.761
================ RETENTION BUSINESS CASE (AUD) ================
Merchants flagged AT_RISK : 1494 of 2000
Total ARR at risk         : $3,369,026
Recoverable ARR (@35% save): $1,179,159
Campaign cost (@$50/account): $74,700
Net benefit               : $1,104,459   (ROI 14.8x)
```

## Quickstart
```bash
python -m venv .venv && source .venv/Scripts/activate   # macOS/Linux: .venv/bin/activate
pip install -r requirements.txt
python src/generate_data.py    # 2,000 synthetic CoralPay merchant accounts
python src/train.py            # ensemble + threshold -> model.joblib
python src/score.py            # -> arr_at_risk_register.csv + business case
```

## Structure
```
src/generate_data.py  # CoralPay account table (swap for your real merchant export)
src/features.py       # feature columns
src/train.py          # ensemble + PR-threshold tuning
src/score.py          # ARR-at-risk register + retention ROI
```

> Ships with a synthetic generator so it runs out of the box. Drop in your real `data/accounts.csv` (same columns) to run on live data.

## License
MIT — © 2026 Gaurav Warke
