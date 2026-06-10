"""
Evaluation for fraud detection.

The headline idea: do NOT pick the threshold at 0.5, and do NOT optimise accuracy.
At 1% fraud, a model predicting "never fraud" is 99% accurate and useless.

Instead we optimise EXPECTED BUSINESS COST. Each decision has a cost:
  - False negative (missed fraud)  -> we eat the transaction amount (fraud loss).
  - False positive (false decline) -> customer friction + review cost (a fixed $).
We sweep the threshold and choose the one that minimises total expected cost on the
validation set. This is exactly the trade-off Amex's decision-science team manages:
catching fraud vs. annoying good customers with declines.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score, roc_auc_score, precision_recall_curve,
    confusion_matrix, brier_score_loss,
)


def ks_statistic(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)
    y = y_true[order]
    cum_pos = np.cumsum(y) / max(y.sum(), 1)
    cum_neg = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return float(np.max(np.abs(cum_pos - cum_neg)))


def optimal_cost_threshold(y_true, scores, amounts, fp_cost=8.0):
    """Sweep thresholds, return the one minimising expected cost.
    fn_cost is the transaction amount (money lost); fp_cost is a flat friction cost."""
    thresholds = np.unique(np.quantile(scores, np.linspace(0.50, 0.9995, 400)))
    best = {"threshold": 0.5, "cost": np.inf}
    curve = []
    amounts = np.asarray(amounts, dtype=float)
    for t in thresholds:
        pred = scores >= t
        fn = (~pred) & (y_true == 1)
        fp = pred & (y_true == 0)
        cost = amounts[fn].sum() + fp_cost * fp.sum()
        curve.append((t, cost))
        if cost < best["cost"]:
            best = {"threshold": float(t), "cost": float(cost)}
    return best, np.array(curve)


def metrics_at_threshold(y_true, scores, threshold):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "threshold": round(float(threshold), 5),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def full_report(y_true, scores, amounts, threshold, brier_uncal=None):
    rep = {
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
        "ks": round(ks_statistic(y_true, scores), 4),
        "brier_calibrated": round(float(brier_score_loss(y_true, scores)), 5),
        **metrics_at_threshold(y_true, scores, threshold),
    }
    if brier_uncal is not None:
        rep["brier_uncalibrated"] = round(float(brier_uncal), 5)
    return rep


def save_plots(y_true, scores, cost_curve, threshold, outdir="reports"):
    import os
    os.makedirs(outdir, exist_ok=True)

    # PR curve
    p, r, _ = precision_recall_curve(y_true, scores)
    plt.figure(figsize=(5, 4))
    plt.plot(r, p)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall (test)")
    plt.tight_layout(); plt.savefig(f"{outdir}/pr_curve.png", dpi=120); plt.close()

    # cost vs threshold
    plt.figure(figsize=(5, 4))
    plt.plot(cost_curve[:, 0], cost_curve[:, 1])
    plt.axvline(threshold, color="r", ls="--", label=f"chosen={threshold:.3f}")
    plt.xlabel("Threshold"); plt.ylabel("Expected cost ($)")
    plt.title("Cost-based threshold selection"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{outdir}/cost_curve.png", dpi=120); plt.close()

    # calibration / reliability
    bins = np.linspace(0, 1, 11)
    idx = np.digitize(scores, bins) - 1
    xs, ys = [], []
    for b in range(10):
        m = idx == b
        if m.sum() > 0:
            xs.append(scores[m].mean()); ys.append(y_true[m].mean())
    plt.figure(figsize=(5, 4))
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.plot(xs, ys, "o-")
    plt.xlabel("Predicted probability"); plt.ylabel("Observed fraud rate")
    plt.title("Calibration (test)")
    plt.tight_layout(); plt.savefig(f"{outdir}/calibration.png", dpi=120); plt.close()
