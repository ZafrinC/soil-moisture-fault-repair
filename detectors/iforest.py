"""Isolation Forest on causal window features of the observed SM5 series."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from detectors.rules import const_run_length, missing


def window_features(y: np.ndarray, sm10: np.ndarray, rain6: np.ndarray) -> np.ndarray:
    s = pd.Series(y)
    d1 = s.diff(1)
    X = np.column_stack([
        d1, s.diff(3), s.diff(6), d1.rolling(6, min_periods=3).std(),
        y - sm10, pd.Series(sm10).diff(1), rain6, np.minimum(const_run_length(y), 48),
    ])
    return np.nan_to_num(X, nan=0.0)


class IForestDetector:
    def fit(self, Xs: list[np.ndarray], n_fit: int = 50000, seed: int = 42):
        X = np.vstack(Xs)
        rng = np.random.default_rng(seed)
        X = X[rng.choice(len(X), min(n_fit, len(X)), replace=False)]
        self.m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=2).fit(X)
        self.ref = -self.m.score_samples(X)        # higher = more anomalous
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.m.score_samples(X)

    def threshold(self, q: float) -> float:
        return float(np.quantile(self.ref, q))

    @staticmethod
    def alarms(y, score, thr):
        return missing(y) | (score > thr)
