"""
End-to-end training pipeline. Run from the project root:

    python3 -m src.train

Produces:
    artifacts/model.joblib   – everything needed to score a new transaction
    reports/metrics.json     – test-set metrics
    reports/*.png            – PR curve, cost curve, calibration plot
"""
from __future__ import annotations
import json
import os
import numpy as np
import pandas as pd
import joblib

from .features import build_features, time_split, get_feature_cols, get_categoricals
from .models import (
    train_gbm, add_sequence_columns, train_sequence_mlp, seq_predict,
    fit_calibrator, ensemble, SEQ_K,
)
from .evaluation import optimal_cost_threshold, full_report, save_plots
from sklearn.metrics import brier_score_loss


def main(data_path="data/transactions.csv"):
    print("· loading + feature engineering")
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df = build_features(df)
    df, seq_cols = add_sequence_columns(df)
    feature_cols = get_feature_cols(df)
    categoricals = get_categoricals(df)
    print(f"  using {len(feature_cols)} features "
          f"({len(categoricals)} categorical, {len(feature_cols)-len(categoricals)} numeric)")

    train, valid, test = time_split(df)
    y_tr, y_va, y_te = train.is_fraud.values, valid.is_fraud.values, test.is_fraud.values
    print(f"  train={len(train):,} valid={len(valid):,} test={len(test):,} "
          f"(fraud rate test={y_te.mean():.3%})")

    print("· training GBM")
    gbm = train_gbm(train, y_tr, feature_cols, categoricals)

    print("· training sequence MLP")
    scaler, mlp = train_sequence_mlp(train, y_tr, seq_cols)

    # raw model scores
    def gbm_p(d): return gbm.predict_proba(d[feature_cols])[:, 1]
    def seq_p(d): return seq_predict(scaler, mlp, d, seq_cols)

    ens_va = ensemble(gbm_p(valid), seq_p(valid))
    ens_te_raw = ensemble(gbm_p(test), seq_p(test))

    print("· calibrating (isotonic, fit on validation)")
    brier_uncal = brier_score_loss(y_te, ens_te_raw)
    calibrator = fit_calibrator(ens_va, y_va)
    ens_va_cal = calibrator.predict(ens_va)
    ens_te_cal = calibrator.predict(ens_te_raw)

    print("· choosing cost-optimal threshold on validation")
    best, _ = optimal_cost_threshold(y_va, ens_va_cal, valid.amount.values, fp_cost=8.0)
    thr = best["threshold"]

    print("· evaluating on the held-out future test slice")
    _, cost_curve_te = optimal_cost_threshold(y_te, ens_te_cal, test.amount.values, fp_cost=8.0)
    report = full_report(y_te, ens_te_cal, test.amount.values, thr, brier_uncal=brier_uncal)

    # baseline: GBM-only at 0.5 for comparison
    from .evaluation import metrics_at_threshold
    report["baseline_gbm_only_thr0.5"] = metrics_at_threshold(y_te, gbm_p(test), 0.5)
    report["chosen_threshold_source"] = "min expected cost on validation"

    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    save_plots(y_te, ens_te_cal, cost_curve_te, thr)

    joblib.dump(
        {"gbm": gbm, "scaler": scaler, "mlp": mlp, "calibrator": calibrator,
         "threshold": thr, "feature_cols": feature_cols, "categoricals": categoricals,
         "seq_cols": seq_cols, "seq_k": SEQ_K, "w_gbm": 0.6},
        "artifacts/model.joblib",
    )
    with open("reports/metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== TEST METRICS ===")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
