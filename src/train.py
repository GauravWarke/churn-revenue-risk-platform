"""Train an XGBoost(+fallback) + logistic-regression ensemble and tune the
decision threshold. Run from the repo root:  python src/train.py"""
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import FEATURE_COLS, build_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception:                                    # graceful fallback
    from sklearn.ensemble import GradientBoostingClassifier
    HAVE_XGB = False


def main() -> None:
    df = build_features().merge(pd.read_csv(ROOT / "data" / "labels.csv"), on="customer_id")
    X, y = df[FEATURE_COLS], df["churned"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)

    if HAVE_XGB:
        booster = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.08,
                                subsample=0.9, eval_metric="logloss")
    else:
        booster = GradientBoostingClassifier(random_state=42)
    linear = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    booster.fit(X_tr, y_tr)
    linear.fit(X_tr, y_tr)

    proba = (booster.predict_proba(X_te)[:, 1] + linear.predict_proba(X_te)[:, 1]) / 2
    auc = roc_auc_score(y_te, proba)
    ap = average_precision_score(y_te, proba)

    # threshold that maximises F1 (proxy for balancing outreach cost vs. recall)
    prec, rec, thr = precision_recall_curve(y_te, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
    best_thr = float(thr[f1.argmax()]) if len(thr) else 0.5

    print(f"Model:      {'XGBoost' if HAVE_XGB else 'GradientBoosting'} + LogisticRegression ensemble")
    print(f"ROC-AUC:    {auc:.3f}")
    print(f"PR-AUC:     {ap:.3f}")
    print(f"Threshold:  {best_thr:.3f} (max F1)")

    joblib.dump({"booster": booster, "linear": linear, "threshold": best_thr},
                ROOT / "model.joblib")
    print(f"Saved model -> {ROOT / 'model.joblib'}")


if __name__ == "__main__":
    main()
