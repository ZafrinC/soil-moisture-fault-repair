"""Covariate-shift weighted conformal prediction (Tibshirani et al., 2019).

Density ratio w(x) = p(target)/p(calibration) from a logistic-regression classifier
(calibration rows labelled 0, unlabeled target rows labelled 1), w = n_cal/n_tgt * p/(1-p),
clipped to [1/50, 50]. For a test point x the quantile is the weighted (1 - alpha) quantile of
{s_i with weight w(X_i)} plus a point mass w(x) at +inf.
Covariates: station features only (no SM5): sm10, rain_24h, t_air, rh, solar, st5, doy_sin,
doy_cos, plus hours_since (gap). Target rows = all hours of the held-out window (unlabeled).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

COVARIATES = ["sm10", "rain_24h", "t_air", "rh", "solar", "st5", "doy_sin", "doy_cos", "hours_since"]
WCLIP = 50.0


class WeightedCP:
    def __init__(self, cal_X: np.ndarray, cal_scores: np.ndarray, alpha: float = 0.10, C: float = 1.0,
                 max_fit: int = 50000, seed: int = 42):
        self.alpha, self.C, self.max_fit, self.seed = alpha, C, max_fit, seed
        ok = np.isfinite(cal_X).all(1) & np.isfinite(cal_scores)
        self.cal_X, self.cal_s = cal_X[ok], cal_scores[ok]

    def fit_target(self, tgt_X: np.ndarray) -> "WeightedCP":
        rng = np.random.default_rng(self.seed)
        tgt_X = tgt_X[np.isfinite(tgt_X).all(1)]
        ci = rng.choice(len(self.cal_X), min(self.max_fit, len(self.cal_X)), replace=False)
        ti = rng.choice(len(tgt_X), min(self.max_fit, len(tgt_X)), replace=False)
        X = np.vstack([self.cal_X[ci], tgt_X[ti]])
        lab = np.r_[np.zeros(len(ci)), np.ones(len(ti))]
        self.sc = StandardScaler().fit(X)
        self.clf = LogisticRegression(C=self.C, max_iter=500).fit(self.sc.transform(X), lab)
        self.ratio = len(ci) / len(ti)
        wc = self.weights(self.cal_X)
        o = np.argsort(self.cal_s)
        self.sorted_s = self.cal_s[o]
        self.cumw = np.cumsum(wc[o])
        self.W = self.cumw[-1]
        return self

    def weights(self, X: np.ndarray) -> np.ndarray:
        p = self.clf.predict_proba(self.sc.transform(np.nan_to_num(X)))[:, 1]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.clip(self.ratio * p / (1 - p), 1 / WCLIP, WCLIP)

    def q(self, X: np.ndarray) -> np.ndarray:
        wx = self.weights(X)
        need = (1 - self.alpha) * (self.W + wx)
        idx = np.searchsorted(self.cumw, need, side="left")
        out = np.full(len(X), np.inf)
        ok = idx < len(self.sorted_s)
        out[ok] = self.sorted_s[idx[ok]]
        return out
