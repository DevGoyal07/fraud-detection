"""
Feature engineering for fraud detection.

Design principle: NO LEAKAGE. Every feature for a given transaction is computed using
only information available at or before that transaction for that card. Expanding
statistics (card history mean/std) explicitly EXCLUDE the current row via shift().
This mirrors how a real-time scoring system sees data and is the single most common
mistake in fraud-detection notebooks.

Feature groups
--------------
Velocity   : how fast is this card transacting right now?
Deviation  : how unusual is this transaction vs the card's own history?
Novelty    : is this a new device / new country for the card?
Temporal   : hour / day / night flags.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# base categoricals always present (synthetic + IEEE)
CATEGORICAL = ["merchant_category", "device_type", "country"]

# --- Optional strong raw features from the real IEEE-CIS dataset ---------------
# These are passed through by src/load_ieee.py when present. On the synthetic data
# they simply don't exist and are skipped, so the same pipeline serves both.
EXTRA_NUMERIC = (
    [f"C{i}" for i in range(1, 15)]      # counting features
    + [f"D{i}" for i in range(1, 16)]    # time-delta features
    + ["dist1", "card1", "card2", "card3", "card5"]
)
EXTRA_CATEGORICAL = (
    ["card4", "card6", "P_emaildomain", "R_emaildomain"]
    + [f"M{i}" for i in range(1, 10)]    # match flags (T/F/unknown)
)

# engineered features that are always computed
ENGINEERED = [
    "log_amount", "hour", "dayofweek", "is_night",
    "time_since_last_s", "txn_count_1h", "amt_sum_1h", "txn_count_24h", "amt_sum_24h",
    "card_txn_index", "amt_vs_card_mean", "amt_z",
    "is_new_device", "is_new_country", "is_foreign",
    "merchant_category", "device_type", "country",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["card_id", "timestamp"]).reset_index(drop=True)
    g = df.groupby("card_id", sort=False)

    # --- Temporal ---
    ts = df["timestamp"]
    df["hour"] = ts.dt.hour
    df["dayofweek"] = ts.dt.dayofweek
    df["is_night"] = ((df["hour"] < 6) | (df["hour"] >= 23)).astype(int)
    df["log_amount"] = np.log1p(df["amount"])

    # --- Velocity: time since last txn on this card ---
    df["time_since_last_s"] = g["timestamp"].diff().dt.total_seconds()
    df["time_since_last_s"] = df["time_since_last_s"].fillna(7 * 24 * 3600)  # long gap if first

    # --- Velocity: rolling counts / sums over trailing time windows (includes current) ---
    # rolling on a datetime index, per card
    idx = df.set_index("timestamp")
    for win, tag in [("1h", "1h"), ("24h", "24h")]:
        roll = idx.groupby("card_id", sort=False)["amount"].rolling(win)
        df[f"txn_count_{tag}"] = roll.count().to_numpy()
        df[f"amt_sum_{tag}"] = roll.sum().to_numpy()

    # --- Deviation: expanding card-history mean/std EXCLUDING current row (shifted) ---
    cum_n = g.cumcount()                                   # 0-based prior count
    csum = g["amount"].cumsum() - df["amount"]             # sum of prior amounts
    csq = g["amount"].apply(lambda s: (s ** 2).cumsum()).to_numpy() - df["amount"].to_numpy() ** 2
    prior_n = cum_n.replace(0, np.nan)
    prior_mean = csum / prior_n
    prior_var = (csq / prior_n) - prior_mean ** 2
    prior_std = np.sqrt(prior_var.clip(lower=1e-6))
    df["card_txn_index"] = cum_n
    df["amt_vs_card_mean"] = (df["amount"] / prior_mean).fillna(1.0).clip(upper=50)
    df["amt_z"] = ((df["amount"] - prior_mean) / prior_std).fillna(0.0).clip(-10, 10)

    # --- Novelty: first time this card uses this device / country ---
    df["is_new_device"] = (~df.duplicated(["card_id", "device_type"])).astype(int)
    df["is_new_country"] = (~df.duplicated(["card_id", "country"])).astype(int)

    # base + any present extra categoricals -> category dtype for HistGB native handling
    for c in CATEGORICAL + [c for c in EXTRA_CATEGORICAL if c in df.columns]:
        df[c] = df[c].astype("category")

    return df


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Engineered features + whichever optional IEEE-CIS columns are present."""
    extra = [c for c in EXTRA_NUMERIC + EXTRA_CATEGORICAL if c in df.columns]
    return ENGINEERED + extra


def get_categoricals(df: pd.DataFrame) -> list[str]:
    return CATEGORICAL + [c for c in EXTRA_CATEGORICAL if c in df.columns]


# kept for backward compatibility (synthetic-only base set)
FEATURE_COLS = ENGINEERED


def time_split(df: pd.DataFrame, train_frac=0.6, valid_frac=0.2):
    """Out-of-time split: train on the earliest transactions, test on the latest.
    Prevents the model from 'seeing the future' — mandatory for honest fraud metrics."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    i_tr, i_va = int(n * train_frac), int(n * (train_frac + valid_frac))
    return df.iloc[:i_tr], df.iloc[i_tr:i_va], df.iloc[i_va:]


if __name__ == "__main__":
    df = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
    feat = build_features(df)
    print("shape:", feat.shape)
    print("fraud rate:", feat.is_fraud.mean())
    print(feat[FEATURE_COLS].dtypes)
    print(feat[["amt_z", "amt_vs_card_mean", "txn_count_1h", "time_since_last_s", "is_new_device"]].describe().round(2).to_string())
