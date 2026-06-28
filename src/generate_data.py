"""Scenario: CoralPay — a Melbourne-based B2B payments SaaS serving ~2,000
Australian SMB merchants. Generates account-level data so the model runs out of
the box. Replace with your real merchant export (same columns)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

STATES = ["VIC", "NSW", "QLD", "WA", "SA", "TAS", "ACT"]
INDUSTRIES = ["Hospitality", "Retail", "Trades", "Professional Services", "Health"]
TIERS = {"Starter": 99, "Growth": 299, "Enterprise": 899}     # base MRR in AUD


def main(n: int = 2000, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    DATA.mkdir(parents=True, exist_ok=True)
    tiers = list(TIERS)
    rows = []
    for mid in range(10000, 10000 + n):
        tier = rng.choice(tiers, p=[0.5, 0.35, 0.15])
        mrr = round(TIERS[tier] * rng.uniform(0.9, 1.6), 2)
        tenure = int(rng.integers(1, 48))
        base_vol = {"Starter": 120, "Growth": 400, "Enterprise": 1500}[tier]
        txn = int(max(1, rng.poisson(base_vol / 30 * rng.uniform(0.5, 1.5))))
        avg_txn = round(rng.uniform(15, 180), 2)
        tickets = int(rng.poisson(1.2))
        fails = int(rng.poisson(0.6))
        last_login = int(rng.exponential(12))

        # higher churn: new accounts, lots of tickets/failures, gone quiet, Starter tier
        risk = (-tenure / 40 + tickets * 0.5 + fails * 0.8
                + last_login / 20 - txn / 500 + (tier == "Starter") * 0.7)
        churned = int(rng.random() < 1 / (1 + np.exp(-(risk - 1.2))))

        rows.append((mid, rng.choice(STATES), rng.choice(INDUSTRIES), tier, mrr,
                     tenure, txn, avg_txn, tickets, fails, last_login, churned))

    cols = ["merchant_id", "state", "industry", "plan_tier", "mrr_aud",
            "tenure_months", "monthly_txn_count", "avg_txn_value_aud",
            "support_tickets_90d", "payment_failures_90d", "days_since_last_login",
            "churned"]
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(DATA / "accounts.csv", index=False)
    print(f"Generated {n} CoralPay merchant accounts "
          f"(churn rate {df['churned'].mean():.1%}) -> {DATA}")


if __name__ == "__main__":
    main()
