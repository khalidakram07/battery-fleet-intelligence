"""
Failure-risk model: a lightweight, explainable classifier that scores each
battery's probability of failure from its telemetry + age.

Kept deliberately simple (logistic-regression-style gradient boosting is overkill
for an MVP) -> this is the '80/20, fastest path to a useful answer' mindset.
A RandomForest gives us a probability AND feature importances we can explain to
non-technical stakeholders.

Writes a `risk_score` (0-100) and `risk_band` (Low/Medium/High) back to the DB.

Run:  python -m src.ml_model
"""
from __future__ import annotations

import os
import sqlite3

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "battery.db")

FEATURES = [
    "state_of_health_pct",
    "internal_resistance_mohm",
    "cycle_count",
    "avg_temp_c",
    "voltage_v",
    "age_months",
]


def _derive_label(df: pd.DataFrame) -> pd.Series:
    """We don't ship 'failed' from the generator into the warehouse (that would be
    leakage / cheating). Instead derive a weak label from the reconciled status +
    physics, mirroring how a real team bootstraps a first model from ops signals."""
    status_fail = df["status_reconciled"].str.lower().isin(["failed", "needs service"])
    physics_fail = (
        (df["state_of_health_pct"] < 70)
        | (df["internal_resistance_mohm"] > 9)
    )
    return (status_fail | physics_fail).astype(int)


def train_and_score(verbose: bool = True):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM batteries", conn)

    y = _derive_label(df)
    X = df[FEATURES].astype(float)

    auc = float("nan")
    if y.nunique() > 1 and len(df) > 40:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        model = RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=42, class_weight="balanced"
        )
        model.fit(X_tr, y_tr)
        try:
            auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
        except ValueError:
            auc = float("nan")
        # Refit on all data for final scoring
        model.fit(X, y)
        proba = model.predict_proba(X)[:, 1]
        importances = dict(zip(FEATURES, model.feature_importances_.round(3)))
    else:
        proba = y.astype(float).values
        importances = {f: 0.0 for f in FEATURES}

    df["risk_score"] = (proba * 100).round(1)
    df["risk_band"] = pd.cut(
        df["risk_score"],
        bins=[-0.1, 33, 66, 100.1],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    df.to_sql("batteries", conn, if_exists="replace", index=False)

    # Persist model metadata for the dashboard / README
    meta = pd.DataFrame([
        {"metric": "model", "value": "RandomForestClassifier (200 trees, depth 6)"},
        {"metric": "rows_scored", "value": str(len(df))},
        {"metric": "holdout_auc", "value": f"{auc:.3f}" if auc == auc else "n/a"},
        {"metric": "high_risk_count", "value": str(int((df["risk_band"] == "High").sum()))},
        {"metric": "top_driver", "value": max(importances, key=importances.get)},
    ])
    meta.to_sql("model_meta", conn, if_exists="replace", index=False)
    pd.DataFrame(
        [{"feature": k, "importance": v} for k, v in importances.items()]
    ).to_sql("feature_importance", conn, if_exists="replace", index=False)

    conn.commit()
    conn.close()

    if verbose:
        print("\n================ FAILURE-RISK MODEL =================")
        print(f"Rows scored      : {len(df)}")
        print(f"Holdout ROC-AUC  : {auc:.3f}" if auc == auc else "Holdout ROC-AUC  : n/a")
        print(f"High-risk assets : {int((df['risk_band'] == 'High').sum())}")
        print("Feature importance:")
        for k, v in sorted(importances.items(), key=lambda x: -x[1]):
            print(f"   {k:<28} {v}")
        print("=====================================================\n")

    return df, importances, auc


if __name__ == "__main__":
    train_and_score()
