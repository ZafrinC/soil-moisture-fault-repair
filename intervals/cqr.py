"""Conformalized quantile regression (Romano et al., 2019) for the anchored reconstructor.
Two LightGBM quantile models (0.05, 0.95) on the same target as lgbm_delta (y_t - y_anchor) and
the same features and training rows (development train); conformity score
E = max(lo - y, y - hi) on development calibrate rows; interval [lo - Q, hi + Q],
Q = (1 - alpha)(1 + 1/n) empirical quantile of E. Hyperparameters = lgbm_delta's (frozen)."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from intervals.aci import split_q


class CQR:
    def __init__(self, params: dict, quantiles=(0.05, 0.95), alpha: float = 0.10):
        self.params, self.qs, self.alpha = dict(params), quantiles, alpha

    def fit(self, X, y_delta):
        p = {k: v for k, v in self.params.items() if k not in ("objective", "alpha")}
        self.lo = lgb.LGBMRegressor(objective="quantile", alpha=self.qs[0], **p).fit(X, y_delta)
        self.hi = lgb.LGBMRegressor(objective="quantile", alpha=self.qs[1], **p).fit(X, y_delta)
        return self

    def raw(self, X, y_anchor):
        lo, hi = self.lo.predict(X) + y_anchor, self.hi.predict(X) + y_anchor
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def calibrate(self, X, y_anchor, y):
        lo, hi = self.raw(X, y_anchor)
        self.Q = split_q(np.maximum(lo - y, y - hi), self.alpha)
        return self

    def interval(self, X, y_anchor):
        lo, hi = self.raw(X, y_anchor)
        return lo - self.Q, hi + self.Q
