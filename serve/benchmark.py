"""
Latency benchmark for the real-time scorer.

Replays a chronological stream of transactions through Scorer.score() one at a time
(as they would arrive in production) and reports per-transaction latency percentiles
and throughput. Run from project root:

    python3 -m serve.benchmark
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from src.features import build_features, time_split, EXTRA_NUMERIC, EXTRA_CATEGORICAL
from serve.score import Scorer


def main(n=20000):
    df = build_features(pd.read_csv("data/transactions.csv", parse_dates=["timestamp"]))
    _, _, test = time_split(df)
    test = test.sort_values("timestamp").head(n)
    extra = [c for c in EXTRA_NUMERIC + EXTRA_CATEGORICAL if c in test.columns]

    scorer = Scorer()
    latencies = []
    declines = 0
    for _, r in test.iterrows():
        txn = {
            "card_id": int(r.card_id), "timestamp": r.timestamp, "amount": float(r.amount),
            "merchant_category": str(r.merchant_category),
            "device_type": str(r.device_type), "country": str(r.country),
        }
        for c in extra:                      # IEEE C/D/M/email fields, if present
            txn[c] = r[c]
        out = scorer.score(txn)
        latencies.append(out["latency_ms"])
        declines += out["decision"] == "DECLINE"

    lat = np.array(latencies)
    print(f"scored {len(lat):,} transactions")
    print(f"declines: {declines:,} ({declines/len(lat):.2%})")
    print(f"latency p50: {np.percentile(lat,50):.3f} ms")
    print(f"latency p95: {np.percentile(lat,95):.3f} ms")
    print(f"latency p99: {np.percentile(lat,99):.3f} ms")
    print(f"max        : {lat.max():.3f} ms")
    print(f"throughput : {1000/lat.mean():,.0f} txn/s (single thread)")


if __name__ == "__main__":
    main()
