"""Load the CoralPay account table and expose the model feature columns."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

FEATURE_COLS = ["mrr_aud", "tenure_months", "monthly_txn_count", "avg_txn_value_aud",
                "support_tickets_90d", "payment_failures_90d", "days_since_last_login"]


def build_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA / "accounts.csv")
    df["tickets_per_month"] = (df["support_tickets_90d"] / 3).round(2)   # derived signal
    return df


if __name__ == "__main__":
    print(build_dataset().head())
