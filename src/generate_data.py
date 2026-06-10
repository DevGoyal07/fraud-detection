"""
Synthetic credit-card transaction stream generator.

Why synthetic? The real target dataset is the Kaggle IEEE-CIS Fraud Detection set
(identity + transaction tables). It can't be downloaded in every environment, so this
generator produces a stream with the SAME structure the pipeline expects:
one row per transaction, each tied to a card_id and a timestamp, with rare fraud.

Crucially, fraud here is injected as *bursts* on compromised cards (rapid, often
higher-value, new-device / foreign transactions). That is what makes velocity and
"deviation-from-card-history" features genuinely predictive — exactly the signal
real fraud systems exploit. To use the real data instead, see data/README.md.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

MERCHANT_CATEGORIES = [
    "grocery", "restaurant", "fuel", "travel", "electronics",
    "fashion", "entertainment", "utilities", "health", "online_marketplace",
]
DEVICE_TYPES = ["ios", "android", "desktop_win", "desktop_mac", "tablet"]
HOME_COUNTRY = "US"
FOREIGN_COUNTRIES = ["GB", "FR", "DE", "NG", "RU", "BR", "IN", "CN"]


def _card_profile(card_id: int) -> dict:
    """A stable spending profile per card so 'normal' behaviour is self-consistent."""
    base = RNG.gamma(shape=2.0, scale=20.0)          # typical ticket size
    cats = RNG.choice(MERCHANT_CATEGORIES, size=RNG.integers(2, 5), replace=False)
    device = RNG.choice(DEVICE_TYPES)
    daily_rate = RNG.uniform(0.2, 2.2)               # avg transactions/day
    return {
        "card_id": card_id,
        "base_amt": base,
        "fav_categories": list(cats),
        "home_device": device,
        "daily_rate": daily_rate,
    }


def generate(
    n_cards: int = 6000,
    days: int = 90,
    fraud_card_fraction: float = 0.12,
    start: str = "2024-01-01",
) -> pd.DataFrame:
    start_ts = pd.Timestamp(start)
    horizon_s = days * 24 * 3600
    rows = []
    tid = 0

    fraud_cards = set(RNG.choice(n_cards, size=int(n_cards * fraud_card_fraction), replace=False))

    for card_id in range(n_cards):
        p = _card_profile(card_id)
        # number of legit transactions for this card over the horizon
        n_legit = RNG.poisson(p["daily_rate"] * days)
        # legit transaction times, sorted
        t_legit = np.sort(RNG.uniform(0, horizon_s, size=n_legit))
        for t in t_legit:
            amt = max(0.5, RNG.lognormal(mean=np.log(p["base_amt"]), sigma=0.5))
            cat = (RNG.choice(p["fav_categories"]) if RNG.random() < 0.8
                   else RNG.choice(MERCHANT_CATEGORIES))
            device = p["home_device"] if RNG.random() < 0.95 else RNG.choice(DEVICE_TYPES)
            country = HOME_COUNTRY if RNG.random() < 0.98 else RNG.choice(FOREIGN_COUNTRIES)
            rows.append((tid, card_id, t, amt, cat, device, country, 0))
            tid += 1

        # fraud burst on compromised cards
        if card_id in fraud_cards and n_legit > 0:
            burst_start = RNG.uniform(0, horizon_s)
            burst_len = RNG.integers(4, 16)                 # several rapid txns
            # account-takeover may reuse the card's own device (~35%) and stay domestic (~30%)
            attacker_device = (p["home_device"] if RNG.random() < 0.35
                               else RNG.choice(DEVICE_TYPES))
            attacker_country = (HOME_COUNTRY if RNG.random() < 0.30
                                else RNG.choice(FOREIGN_COUNTRIES))
            t = burst_start
            for _ in range(burst_len):
                t += RNG.exponential(scale=120)             # seconds apart -> high velocity
                if t > horizon_s:
                    break
                if RNG.random() < 0.65:                     # larger-than-usual ticket
                    amt = max(1.0, RNG.lognormal(mean=np.log(p["base_amt"] * RNG.uniform(1.5, 6)), sigma=0.6))
                else:                                        # blends in with normal spend
                    amt = max(1.0, RNG.lognormal(mean=np.log(p["base_amt"]), sigma=0.5))
                cat = RNG.choice(["electronics", "online_marketplace", "travel", "fashion"])
                rows.append((tid, card_id, t, amt, cat, attacker_device, attacker_country, 1))
                tid += 1

    df = pd.DataFrame(
        rows,
        columns=["transaction_id", "card_id", "t_offset_s", "amount",
                 "merchant_category", "device_type", "country", "is_fraud"],
    )
    df["timestamp"] = start_ts + pd.to_timedelta(df["t_offset_s"], unit="s")
    df = df.drop(columns="t_offset_s").sort_values("timestamp").reset_index(drop=True)
    df["is_foreign"] = (df["country"] != HOME_COUNTRY).astype(int)
    return df


if __name__ == "__main__":
    import os
    df = generate()
    os.makedirs("data", exist_ok=True)
    df.to_parquet("data/transactions.parquet") if False else df.to_csv("data/transactions.csv", index=False)
    n = len(df)
    f = int(df.is_fraud.sum())
    print(f"rows={n:,}  cards={df.card_id.nunique():,}  fraud={f:,} ({f/n:.2%})")
    print(df.head().to_string())
