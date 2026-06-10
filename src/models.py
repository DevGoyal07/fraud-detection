"""
Models for the hybrid fraud detector.

1. GBM  : HistGradientBoostingClassifier — histogram-based gradient boosting, the same
          family of algorithm as LightGBM (drop-in: see models/lightgbm_variant.py).
          Native categorical support + class_weight='balanced' for the 1% fraud rate.

2. SEQ  : A sequence model over each card's recent transaction window. Here it is a
          compact MLP over the last-K lagged signals (runs with scikit-learn anywhere).
          The production variant is a PyTorch LSTM in models/lstm_torch.py, which is the
          architecture Amex uses for transaction sequences.

3. ENSEMBLE + CALIBRATION : average the two scores, then isotonic-calibrate so the output
          is an honest probability (Brier score reported before/after).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression


# signals lagged to form the per-card sequence window
SEQ_BASE = ["log_amount", "amt_z", "is_foreign", "log_time_since_last"]
SEQ_K = 4  # look back this many transactions


# ----------------------------- GBM -----------------------------
def train_gbm(X_tr: pd.DataFrame, y_tr: np.ndarray,
              feature_cols: list[str], categorical: list[str]) -> HistGradientBoostingClassifier:
    cat_mask = [c in categorical for c in feature_cols]
    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_depth=None,
        max_leaf_nodes=63,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        categorical_features=cat_mask,
        class_weight="balanced",
        random_state=0,
    )
    model.fit(X_tr[feature_cols], y_tr)
    return model


# --------------------------- SEQUENCE ---------------------------
def add_sequence_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build lagged per-card signals -> a flat window the MLP can consume."""
    df = df.sort_values(["card_id", "timestamp"]).copy()
    df["log_time_since_last"] = np.log1p(df["time_since_last_s"])
    g = df.groupby("card_id", sort=False)
    seq_cols = list(SEQ_BASE)
    for k in range(1, SEQ_K + 1):
        for base in SEQ_BASE:
            col = f"{base}_lag{k}"
            df[col] = g[base].shift(k).fillna(0.0)
            seq_cols.append(col)
    return df, seq_cols


def train_sequence_mlp(X_tr: pd.DataFrame, y_tr: np.ndarray, seq_cols: list[str],
                       neg_ratio: int = 12, seed: int = 0):
    """MLP imbalance handling: keep all fraud, undersample legit to neg_ratio:1."""
    rng = np.random.default_rng(seed)
    pos = np.where(y_tr == 1)[0]
    neg = np.where(y_tr == 0)[0]
    keep_neg = rng.choice(neg, size=min(len(neg), len(pos) * neg_ratio), replace=False)
    idx = np.concatenate([pos, keep_neg])
    rng.shuffle(idx)

    scaler = StandardScaler().fit(X_tr[seq_cols].iloc[idx])
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=1e-3,
        batch_size=256,
        max_iter=60,
        early_stopping=True,
        random_state=seed,
    )
    mlp.fit(scaler.transform(X_tr[seq_cols].iloc[idx]), y_tr[idx])
    return scaler, mlp


def seq_predict(scaler, mlp, X: pd.DataFrame, seq_cols: list[str]) -> np.ndarray:
    return mlp.predict_proba(scaler.transform(X[seq_cols]))[:, 1]


# ----------------------- ENSEMBLE + CALIBRATION -----------------------
def fit_calibrator(scores_valid: np.ndarray, y_valid: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(scores_valid, y_valid)
    return iso


def ensemble(gbm_p: np.ndarray, seq_p: np.ndarray, w_gbm: float = 0.6) -> np.ndarray:
    return w_gbm * gbm_p + (1 - w_gbm) * seq_p
