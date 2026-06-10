"""
Lightweight smoke tests — no pytest required.

    python3 -m tests.test_pipeline

Checks the contracts that matter:
  - no label leakage in the time split (test is strictly after train)
  - features are causal (first transaction of a card has no future info)
  - the trained scorer returns a valid, bounded probability and a decision
"""
import sys
import pandas as pd
from src.generate_data import generate
from src.features import build_features, time_split, FEATURE_COLS


def test_time_split_is_ordered():
    df = build_features(generate(n_cards=300, days=30))
    tr, va, te = time_split(df)
    assert tr.timestamp.max() <= va.timestamp.min(), "train/valid overlap in time"
    assert va.timestamp.max() <= te.timestamp.min(), "valid/test overlap in time"
    print("ok  time split is chronological (no look-ahead)")


def test_features_present_and_finite():
    df = build_features(generate(n_cards=300, days=30))
    for c in FEATURE_COLS:
        assert c in df.columns, f"missing feature {c}"
    num = df[[c for c in FEATURE_COLS if df[c].dtype.kind in "if"]]
    assert num.notna().all().all(), "NaNs in numeric features"
    print("ok  all features present and finite")


def test_first_txn_has_no_history():
    df = build_features(generate(n_cards=300, days=30))
    first = df.sort_values(["card_id", "timestamp"]).groupby("card_id").head(1)
    assert (first.card_txn_index == 0).all(), "first txn should have prior count 0"
    print("ok  first transaction per card carries no future/history leak")


def test_scorer_contract():
    try:
        from serve.score import Scorer
        s = Scorer()
    except FileNotFoundError:
        print("skip scorer test (run `python3 -m src.train` first to create artifacts/model.joblib)")
        return
    out = s.score({"card_id": 1, "timestamp": "2024-04-01T03:00:00", "amount": 999.0,
                   "merchant_category": "electronics", "device_type": "android", "country": "RU"})
    assert 0.0 <= out["fraud_probability"] <= 1.0, "probability out of range"
    assert out["decision"] in {"APPROVE", "DECLINE"}, "invalid decision"
    print("ok  scorer returns bounded probability + valid decision")


if __name__ == "__main__":
    fns = [test_time_split_is_ordered, test_features_present_and_finite,
           test_first_txn_has_no_history, test_scorer_contract]
    for fn in fns:
        fn()
    print("\nall smoke tests passed")
