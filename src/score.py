"""Score every account and emit a ranked revenue-at-risk register.
Run after train.py:  python src/score.py"""
import os
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import FEATURE_COLS, build_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    model = joblib.load(ROOT / "model.joblib")
    feats = build_features()
    values = pd.read_csv(ROOT / "data" / "labels.csv")[["customer_id", "annual_value"]]

    X = feats[FEATURE_COLS]
    proba = (model["booster"].predict_proba(X)[:, 1]
             + model["linear"].predict_proba(X)[:, 1]) / 2

    out = feats[["customer_id"]].copy()
    out["churn_probability"] = proba.round(4)
    out = out.merge(values, on="customer_id")
    out["revenue_at_risk"] = (out["churn_probability"] * out["annual_value"]).round(2)
    out["flag"] = out["churn_probability"].ge(model["threshold"]).map(
        {True: "AT_RISK", False: "ok"})
    out = out.sort_values("revenue_at_risk", ascending=False)

    out.to_csv(ROOT / "revenue_at_risk_register.csv", index=False)
    print(out.head(10).to_string(index=False))
    flagged = int((out["flag"] == "AT_RISK").sum())
    print(f"\nWrote revenue_at_risk_register.csv "
          f"({len(out)} accounts, {flagged} flagged AT_RISK)")


if __name__ == "__main__":
    main()
