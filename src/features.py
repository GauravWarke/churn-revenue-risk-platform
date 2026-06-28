"""RFM feature engineering from the raw transaction log."""
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REF_DATE = datetime(2026, 1, 1)

FEATURE_COLS = ["recency", "frequency", "monetary", "avg_amount", "tenure"]


def build_features() -> pd.DataFrame:
    tx = pd.read_csv(DATA / "transactions.csv", parse_dates=["date"])
    g = tx.groupby("customer_id")
    feats = pd.DataFrame({
        "recency": (REF_DATE - g["date"].max()).dt.days,        # days since last txn
        "frequency": g["amount"].count(),                        # # of transactions
        "monetary": g["amount"].sum(),                           # total spend
        "avg_amount": g["amount"].mean(),
        "tenure": (g["date"].max() - g["date"].min()).dt.days,   # span of activity
    }).reset_index()
    feats["tenure"] = feats["tenure"].fillna(0)
    return feats


if __name__ == "__main__":
    print(build_features().head())
