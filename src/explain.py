"""
Explainability.

Global : permutation importance — which features drive the GBM's ranking (PR-AUC drop
         when a feature is shuffled). Run from project root:  python3 -m src.explain

Local  : per-transaction "reason codes" — the features most abnormal for this card vs its
         own history, returned alongside every flagged transaction. Regulated financial
         decisions require an explanation; this is the lightweight, dependency-free version.
         The production explainer is SHAP (see comments / optional install in requirements).
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, make_scorer

from .features import build_features, time_split
from .models import add_sequence_columns

# human-readable phrasing for local reason codes
REASON_TEXT = {
    "txn_count_1h": "unusually high transaction velocity (last hour)",
    "txn_count_24h": "high transaction count (last 24h)",
    "amt_z": "amount far above this card's normal spend",
    "amt_vs_card_mean": "amount is a large multiple of card's typical ticket",
    "time_since_last_s": "rapid succession after previous transaction",
    "is_foreign": "foreign-country transaction",
    "is_new_device": "first time seen on this device",
    "is_new_country": "first time seen in this country",
    "log_amount": "large transaction amount",
    "is_night": "transaction at unusual hour",
}


def global_importance(n_sample=15000, n_repeats=4):
    bundle = joblib.load("artifacts/model.joblib")
    gbm = bundle["gbm"]
    feature_cols = bundle["feature_cols"]
    df = build_features(pd.read_csv("data/transactions.csv", parse_dates=["timestamp"]))
    df, _ = add_sequence_columns(df)
    _, valid, _ = time_split(df)
    valid = valid.sample(min(n_sample, len(valid)), random_state=0)
    scorer = make_scorer(average_precision_score, response_method="predict_proba")
    r = permutation_importance(
        gbm, valid[feature_cols], valid.is_fraud.values,
        scoring=scorer, n_repeats=n_repeats, random_state=0, n_jobs=1,
    )
    imp = (pd.DataFrame({"feature": feature_cols,
                         "importance": r.importances_mean.round(4),
                         "std": r.importances_std.round(4)})
           .sort_values("importance", ascending=False)
           .reset_index(drop=True))
    return imp


def local_reasons(row: pd.Series, top_k=3) -> list[str]:
    """Heuristic reason codes from the most abnormal features of one transaction."""
    signals = {
        "txn_count_1h": (row.get("txn_count_1h", 1) - 1) / 3,
        "amt_z": max(row.get("amt_z", 0), 0) / 3,
        "amt_vs_card_mean": (row.get("amt_vs_card_mean", 1) - 1) / 3,
        "is_foreign": row.get("is_foreign", 0),
        "is_new_device": row.get("is_new_device", 0),
        "is_new_country": row.get("is_new_country", 0),
        "is_night": row.get("is_night", 0),
    }
    ranked = sorted(signals.items(), key=lambda kv: kv[1], reverse=True)
    return [REASON_TEXT[k] for k, v in ranked[:top_k] if v > 0.3]


if __name__ == "__main__":
    imp = global_importance()
    print("=== GLOBAL PERMUTATION IMPORTANCE (PR-AUC drop) ===")
    print(imp.to_string(index=False))
    imp.to_csv("reports/feature_importance.csv", index=False)
