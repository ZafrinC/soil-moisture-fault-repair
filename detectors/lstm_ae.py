"""LSTM autoencoder over the last 24 h (causal window ending at t); the alarm score is
the reconstruction MSE of the window. Trained on clean development train data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from detectors.rules import missing

SEQ = 24


def seq_features(y: np.ndarray, sm10: np.ndarray, rain1: np.ndarray) -> np.ndarray:
    s = pd.Series(y)
    X = np.column_stack([s.diff(1) * 100, (y - sm10) * 10, pd.Series(sm10).diff(1) * 100,
                         np.log1p(np.nan_to_num(rain1, nan=0.0))])
    return np.nan_to_num(X, nan=0.0).astype("float32")


def windows(X: np.ndarray, ends: np.ndarray) -> np.ndarray:
    return np.stack([X[e - SEQ + 1:e + 1] for e in ends])


class LSTMAE:
    def __init__(self, hidden: int = 32, epochs: int = 5, seed: int = 42, threads: int = 2):
        import torch
        torch.manual_seed(seed)
        torch.set_num_threads(threads)
        self.hidden, self.epochs, self.seed = hidden, epochs, seed

    def _net(self, nf):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.enc = nn.LSTM(nf, self.hidden, batch_first=True)
                s.dec = nn.LSTM(self.hidden, self.hidden, batch_first=True)
                s.out = nn.Linear(self.hidden, nf)

            def forward(s, x):
                _, (h, _) = s.enc(x)
                z = h[-1].unsqueeze(1).repeat(1, x.shape[1], 1)
                o, _ = s.dec(z)
                return s.out(o)
        return Net()

    def fit(self, W: np.ndarray):
        import torch
        self.net = self._net(W.shape[2])
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        X = torch.from_numpy(W)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(X), generator=g)
            for i in range(0, len(X), 256):
                xb = X[perm[i:i + 256]]
                opt.zero_grad()
                loss = ((self.net(xb) - xb) ** 2).mean()
                loss.backward()
                opt.step()
        self.ref = self.score(W)
        return self

    def score(self, W: np.ndarray) -> np.ndarray:
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(W), 4096):
                xb = torch.from_numpy(W[i:i + 4096])
                out.append(((self.net(xb) - xb) ** 2).mean(dim=(1, 2)).numpy())
        return np.concatenate(out)

    def threshold(self, q: float) -> float:
        return float(np.quantile(self.ref, q))

    @staticmethod
    def alarms(y, score, thr):
        return missing(y) | (score > thr)
