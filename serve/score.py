"""
Real-time scoring engine.

Maintains per-card state in memory (running stats + a short window of recent signals)
so a single incoming transaction can be scored with the SAME features used in training,
without re-reading history from a database. This is what makes millisecond scoring
possible. The state object is what you would back with Redis / a feature store in prod.

Returns: calibrated fraud probability, an approve/decline decision at the cost-optimal
threshold, human-readable reason codes, and the scoring latency.
"""
from __future__ import annotations
import time
import math
from collections import deque, defaultdict
import numpy as np
import pandas as pd
import joblib

from src.models import SEQ_BASE
from src.explain import local_reasons

HOME_COUNTRY = "US"


class CardState:
    __slots__ = ("n", "sum", "sumsq", "last_ts", "recent", "devices", "countries", "seq")

    def __init__(self, seq_k):
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.last_ts = None
        self.recent = deque()                 # (ts, amount) within 24h
        self.devices = set()
        self.countries = set()
        self.seq = deque(maxlen=seq_k)         # previous SEQ_BASE vectors


class Scorer:
    def __init__(self, model_path="artifacts/model.joblib"):
        b = joblib.load(model_path)
        self.gbm = b["gbm"]; self.scaler = b["scaler"]; self.mlp = b["mlp"]
        self.calibrator = b["calibrator"]; self.threshold = b["threshold"]
        self.feature_cols = b["feature_cols"]; self.seq_cols = b["seq_cols"]
        self.categoricals = b.get("categoricals", ["merchant_category", "device_type", "country"])
        self.seq_k = b["seq_k"]; self.w_gbm = b["w_gbm"]
        self.state = defaultdict(lambda: CardState(self.seq_k))

    def _features(self, txn: dict, st: CardState) -> dict:
        ts = pd.Timestamp(txn["timestamp"])
        amt = float(txn["amount"])
        # expanding (prior) stats — exclude current
        if st.n > 0:
            mean = st.sum / st.n
            var = max(st.sumsq / st.n - mean ** 2, 1e-6)
            std = math.sqrt(var)
        else:
            mean, std = amt, 1.0
        amt_z = max(min((amt - mean) / std, 10), -10) if st.n > 0 else 0.0
        amt_vs_mean = min(amt / mean, 50) if mean > 0 else 1.0
        tsl = (ts - st.last_ts).total_seconds() if st.last_ts is not None else 7 * 24 * 3600

        # rolling windows
        cutoff_1h = ts - pd.Timedelta("1h"); cutoff_24h = ts - pd.Timedelta("24h")
        c1 = a1 = c24 = a24 = 0
        for (t_old, a_old) in st.recent:
            if t_old >= cutoff_24h:
                c24 += 1; a24 += a_old
                if t_old >= cutoff_1h:
                    c1 += 1; a1 += a_old
        c1 += 1; a1 += amt; c24 += 1; a24 += amt   # include current

        return {
            "log_amount": math.log1p(amt),
            "hour": ts.hour, "dayofweek": ts.dayofweek,
            "is_night": int(ts.hour < 6 or ts.hour >= 23),
            "time_since_last_s": tsl,
            "txn_count_1h": c1, "amt_sum_1h": a1,
            "txn_count_24h": c24, "amt_sum_24h": a24,
            "card_txn_index": st.n,
            "amt_vs_card_mean": amt_vs_mean, "amt_z": amt_z,
            "is_new_device": int(txn["device_type"] not in st.devices),
            "is_new_country": int(txn["country"] not in st.countries),
            "is_foreign": int(txn["country"] != HOME_COUNTRY),
            "merchant_category": txn["merchant_category"],
            "device_type": txn["device_type"], "country": txn["country"],
            "log_time_since_last": math.log1p(tsl),
        }

    def _seq_vector(self, feats: dict, st: CardState) -> np.ndarray:
        cur = [feats[b] for b in SEQ_BASE]
        vec = list(cur)
        lags = list(st.seq)[::-1]              # most recent first -> lag1, lag2...
        for k in range(self.seq_k):
            if k < len(lags):
                vec.extend(lags[k])
            else:
                vec.extend([0.0] * len(SEQ_BASE))
        return np.asarray(vec, dtype=float).reshape(1, -1)

    def _update(self, txn: dict, feats: dict, st: CardState):
        ts = pd.Timestamp(txn["timestamp"]); amt = float(txn["amount"])
        st.n += 1; st.sum += amt; st.sumsq += amt ** 2; st.last_ts = ts
        st.recent.append((ts, amt))
        cutoff = ts - pd.Timedelta("24h")
        while st.recent and st.recent[0][0] < cutoff:
            st.recent.popleft()
        st.devices.add(txn["device_type"]); st.countries.add(txn["country"])
        st.seq.append([feats[b] for b in SEQ_BASE])

    def score(self, txn: dict) -> dict:
        t0 = time.perf_counter()
        st = self.state[txn["card_id"]]
        feats = self._features(txn, st)

        # assemble the full feature row: engineered features from `feats`, plus any
        # extra model columns (e.g. IEEE C/D/M fields) supplied on the incoming txn.
        row = {}
        for c in self.feature_cols:
            if c in feats:
                row[c] = feats[c]
            elif c in txn:
                row[c] = txn[c]
            else:
                row[c] = "unknown" if c in self.categoricals else float("nan")
        X = pd.DataFrame([row])
        for c in self.categoricals:
            X[c] = X[c].astype("category")
        gbm_p = float(self.gbm.predict_proba(X[self.feature_cols])[:, 1][0])

        seq_v = self.scaler.transform(
            pd.DataFrame(self._seq_vector(feats, st), columns=self.seq_cols))
        seq_p = float(self.mlp.predict_proba(seq_v)[:, 1][0])

        raw = self.w_gbm * gbm_p + (1 - self.w_gbm) * seq_p
        prob = float(self.calibrator.predict([raw])[0])
        decision = "DECLINE" if prob >= self.threshold else "APPROVE"

        self._update(txn, feats, st)
        latency_ms = (time.perf_counter() - t0) * 1000
        out = {"fraud_probability": round(prob, 4), "decision": decision,
               "latency_ms": round(latency_ms, 3)}
        if decision == "DECLINE":
            out["reason_codes"] = local_reasons(pd.Series(feats))
        return out


if __name__ == "__main__":
    s = Scorer()
    demo = {"card_id": 999999, "timestamp": "2024-04-01T03:14:00", "amount": 1450.0,
            "merchant_category": "electronics", "device_type": "android", "country": "RU"}
    # warm the card with a couple of normal txns first
    s.score({"card_id": 999999, "timestamp": "2024-03-20T12:00:00", "amount": 30.0,
             "merchant_category": "grocery", "device_type": "ios", "country": "US"})
    print(s.score(demo))
