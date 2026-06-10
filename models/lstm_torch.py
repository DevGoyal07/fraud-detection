"""
PyTorch LSTM sequence model — the PRODUCTION variant of the sequence component.

This is the architecture family Amex uses for transaction sequences (LSTM over a card's
recent activity, combined with a gradient-boosting model). It is kept separate because
torch is heavy and not needed to run the core pipeline. Install and use it where a GPU /
torch is available (e.g. Colab):

    pip install torch
    python3 -m models.lstm_torch     # trains on data/transactions.csv

It consumes the same per-card windows as the scikit-learn sequence MLP (last-K signals),
but as an ordered sequence rather than a flattened vector, letting the LSTM model order.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_OK = True
except ImportError:
    TORCH_OK = False


class FraudLSTM(nn.Module if TORCH_OK else object):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):                       # x: (batch, seq_len, n_features)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)   # logit from last timestep


def build_sequences(df: pd.DataFrame, base_cols, seq_len=8):
    """For each transaction, build the ordered window of the last `seq_len` txns of its card."""
    df = df.sort_values(["card_id", "timestamp"])
    seqs, labels = [], []
    for _, g in df.groupby("card_id", sort=False):
        arr = g[base_cols].to_numpy(dtype=np.float32)
        y = g["is_fraud"].to_numpy()
        for i in range(len(g)):
            lo = max(0, i - seq_len + 1)
            window = arr[lo:i + 1]
            if len(window) < seq_len:
                pad = np.zeros((seq_len - len(window), arr.shape[1]), dtype=np.float32)
                window = np.vstack([pad, window])
            seqs.append(window); labels.append(y[i])
    return np.stack(seqs), np.array(labels)


def train(data_path="data/transactions.csv", seq_len=8, epochs=3):
    if not TORCH_OK:
        raise SystemExit("torch not installed. `pip install torch` to use this module.")
    from src.features import build_features, time_split
    from src.models import add_sequence_columns, SEQ_BASE

    df = build_features(pd.read_csv(data_path, parse_dates=["timestamp"]))
    df, _ = add_sequence_columns(df)
    base = SEQ_BASE
    tr, va, te = time_split(df)

    Xtr, ytr = build_sequences(tr, base, seq_len)
    Xte, yte = build_sequences(te, base, seq_len)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FraudLSTM(n_features=len(base)).to(device)
    pos_weight = torch.tensor([(ytr == 0).sum() / max((ytr == 1).sum(), 1)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    ds = TensorDataset(torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=512, shuffle=True)
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward(); opt.step()
        print(f"epoch {ep+1}/{epochs} done")

    model.eval()
    with torch.no_grad():
        from sklearn.metrics import average_precision_score
        p = torch.sigmoid(model(torch.tensor(Xte).to(device))).cpu().numpy()
    print("test PR-AUC:", round(average_precision_score(yte, p), 4))
    torch.save(model.state_dict(), "artifacts/lstm.pt")


if __name__ == "__main__":
    train()
