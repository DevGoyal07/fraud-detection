"""
Load the real Kaggle IEEE-CIS Fraud Detection data into the pipeline's schema.

Expected input files (place them in data/ieee/):
    data/ieee/train_transaction.csv
    data/ieee/train_identity.csv     (optional; adds DeviceType)

Only the *train* files are used because the Kaggle test files are unlabeled. We make our
own out-of-time split later (src.features.time_split). Run from project root:

    python3 -m src.load_ieee

This writes data/transactions.csv with the same columns the synthetic generator produces,
so `python3 -m src.train` works with NO other changes.

Column mapping
--------------
TransactionID  -> transaction_id
isFraud        -> is_fraud
TransactionDT  -> timestamp   (seconds offset added to a reference date)
TransactionAmt -> amount
card1/2/3/5 + addr1 -> card_id   (composite proxy for a card/account)
ProductCD      -> merchant_category
DeviceType     -> device_type   (from identity; 'unknown' if missing)
addr2          -> country        (modal region -> 'US' home; others -> 'C<code>')
"""
from __future__ import annotations
import os
import pandas as pd

IEEE_DIR = "data/ieee"
REF_DATE = pd.Timestamp("2017-12-01")        # standard reference for TransactionDT
OUT = "data/transactions.csv"

# strong raw columns passed straight through to the model (see src/features.py)
EXTRA_NUM = [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 16)] + ["dist1"]
EXTRA_CAT = ["card4", "card6", "P_emaildomain", "R_emaildomain"] + [f"M{i}" for i in range(1, 10)]

BASE_TXN = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt",
            "ProductCD", "card1", "card2", "card3", "card5", "addr1", "addr2"]
TXN_COLS = BASE_TXN + EXTRA_NUM + EXTRA_CAT


def _card_id(df: pd.DataFrame) -> pd.Series:
    parts = [df[c].astype("Int64").astype(str).fillna("NA")
             for c in ["card1", "card2", "card3", "card5", "addr1"]]
    uid = parts[0]
    for p in parts[1:]:
        uid = uid.str.cat(p, sep="_")
    # turn the string uid into a compact integer id
    return uid.astype("category").cat.codes.astype(int)


def _country(addr2: pd.Series) -> pd.Series:
    mode = addr2.dropna().mode()
    home = mode.iloc[0] if len(mode) else None

    def lab(v):
        if pd.isna(v):
            return "US"            # missing region -> treat as home (very common in this data)
        if home is not None and v == home:
            return "US"
        return f"C{int(v)}"
    return addr2.map(lab)


def main():
    txn_path = os.path.join(IEEE_DIR, "train_transaction.csv")
    if not os.path.exists(txn_path):
        raise SystemExit(
            f"Missing {txn_path}.\nDownload with:\n"
            "  kaggle competitions download -c ieee-fraud-detection\n"
            f"then unzip train_transaction.csv (and train_identity.csv) into {IEEE_DIR}/"
        )

    print("· reading train_transaction.csv (selected columns)")
    txn = pd.read_csv(txn_path, usecols=lambda c: c in TXN_COLS)

    device = pd.Series("unknown", index=txn.index)
    id_path = os.path.join(IEEE_DIR, "train_identity.csv")
    if os.path.exists(id_path):
        print("· merging DeviceType from train_identity.csv")
        ident = pd.read_csv(id_path, usecols=lambda c: c in {"TransactionID", "DeviceType"})
        txn = txn.merge(ident, on="TransactionID", how="left")
        device = txn.get("DeviceType", device).fillna("unknown").replace("", "unknown")

    out = pd.DataFrame({
        "transaction_id": txn["TransactionID"].astype(int),
        "card_id": _card_id(txn),
        "timestamp": REF_DATE + pd.to_timedelta(txn["TransactionDT"], unit="s"),
        "amount": txn["TransactionAmt"].astype(float),
        "merchant_category": txn["ProductCD"].fillna("unknown").astype(str),
        "device_type": device.astype(str),
        "country": _country(txn["addr2"]),
        "is_fraud": txn["isFraud"].astype(int),
        # keep card numerics as standalone features too
        "card1": txn.get("card1"), "card2": txn.get("card2"),
        "card3": txn.get("card3"), "card5": txn.get("card5"),
    })
    # pass through strong raw IEEE columns (numeric kept as-is incl. NaN; categoricals filled)
    for c in EXTRA_NUM:
        if c in txn.columns:
            out[c] = pd.to_numeric(txn[c], errors="coerce")
    for c in EXTRA_CAT:
        if c in txn.columns:
            out[c] = txn[c].fillna("unknown").astype(str).replace("", "unknown")
    out["is_foreign"] = (out["country"] != "US").astype(int)
    out = out.sort_values("timestamp").reset_index(drop=True)

    os.makedirs("data", exist_ok=True)
    out.to_csv(OUT, index=False)
    n, f = len(out), int(out.is_fraud.sum())
    print(f"wrote {OUT}: rows={n:,} cards={out.card_id.nunique():,} "
          f"fraud={f:,} ({f/n:.2%}) foreign={out.is_foreign.mean():.2%}")
    print(out.head().to_string())


if __name__ == "__main__":
    main()
