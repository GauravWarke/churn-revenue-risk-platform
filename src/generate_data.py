"""Generate synthetic transactional data + churn labels so the project runs
end-to-end with no external data. Replace with your real data later."""
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REF_DATE = datetime(2026, 1, 1)


def main(n_customers: int = 2000, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    DATA.mkdir(parents=True, exist_ok=True)

    tx_rows, label_rows = [], []
    for cid in range(n_customers):
        engagement = rng.beta(2, 2)                      # latent 0..1 "health"
        n_tx = max(1, int(rng.poisson(2 + engagement * 20)))
        last_gap = int(rng.exponential(10 + (1 - engagement) * 120))
        monetary_mean = rng.gamma(2.0, 30 + engagement * 100)

        for t in range(n_tx):
            days_ago = last_gap + int(rng.exponential(20)) * t
            date = REF_DATE - timedelta(days=days_ago)
            amount = max(1.0, rng.normal(monetary_mean, monetary_mean * 0.3))
            tx_rows.append((cid, date.strftime("%Y-%m-%d"), round(float(amount), 2)))

        # churn likelihood: low engagement + long gap + low frequency
        logit = 2.5 - engagement * 4 + last_gap / 100 - n_tx / 15
        p_churn = 1 / (1 + np.exp(-logit))
        churned = int(rng.random() < p_churn)
        label_rows.append((cid, churned, round(float(monetary_mean * n_tx), 2)))

    pd.DataFrame(tx_rows, columns=["customer_id", "date", "amount"]).to_csv(
        DATA / "transactions.csv", index=False)
    pd.DataFrame(label_rows, columns=["customer_id", "churned", "annual_value"]).to_csv(
        DATA / "labels.csv", index=False)
    print(f"Generated {len(tx_rows)} transactions for {n_customers} customers -> {DATA}")


if __name__ == "__main__":
    main()
