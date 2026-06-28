"""Score every CoralPay merchant, emit a ranked ARR-at-risk register, and
quantify the retention-campaign business case. Run:  python src/score.py"""
import os
import sys
from pathlib import Path

import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import FEATURE_COLS, build_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Retention business assumptions (tune to your org)
RETENTION_UPLIFT = 0.35        # share of flagged churners a campaign saves
COST_PER_OUTREACH = 50.0       # AUD cost to contact one at-risk merchant


def main() -> None:
    model = joblib.load(ROOT / "model.joblib")
    df = build_dataset()
    proba = (model["booster"].predict_proba(df[FEATURE_COLS])[:, 1]
             + model["linear"].predict_proba(df[FEATURE_COLS])[:, 1]) / 2

    df["churn_probability"] = proba.round(4)
    df["arr_aud"] = (df["mrr_aud"] * 12).round(2)
    df["arr_at_risk"] = (df["arr_aud"] * df["churn_probability"]).round(2)
    df["flag"] = df["churn_probability"].ge(model["threshold"]).map(
        {True: "AT_RISK", False: "ok"})

    register = df.sort_values("arr_at_risk", ascending=False)[
        ["merchant_id", "state", "industry", "plan_tier", "mrr_aud", "arr_aud",
         "churn_probability", "arr_at_risk", "flag"]]
    register.to_csv(ROOT / "arr_at_risk_register.csv", index=False)

    flagged = register[register["flag"] == "AT_RISK"]
    arr_at_risk = float(flagged["arr_at_risk"].sum())
    recoverable = arr_at_risk * RETENTION_UPLIFT
    campaign_cost = len(flagged) * COST_PER_OUTREACH
    net = recoverable - campaign_cost
    roi = (net / campaign_cost) if campaign_cost else 0.0

    print(register.head(8).to_string(index=False))
    print("\n================ RETENTION BUSINESS CASE (AUD) ================")
    print(f"Merchants flagged AT_RISK : {len(flagged)} of {len(register)}")
    print(f"Total ARR at risk         : ${arr_at_risk:,.0f}")
    print(f"Recoverable ARR (@{RETENTION_UPLIFT:.0%} save): ${recoverable:,.0f}")
    print(f"Campaign cost (@${COST_PER_OUTREACH:.0f}/account): ${campaign_cost:,.0f}")
    print(f"Net benefit               : ${net:,.0f}   (ROI {roi:,.1f}x)")
    print(f"\nRecommendation: prioritise the top {min(50, len(flagged))} accounts by "
          f"ARR-at-risk for Customer Success outreach this week.")
    print("Wrote arr_at_risk_register.csv")


if __name__ == "__main__":
    main()
