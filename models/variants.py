"""B11 part B reconstructor variants (M1, M5). All causal; all predict SM5 at target t from anchor a < t.

# ROLE: tuning   (fitted and selected on development data only; never imports the test fault family)

TreeModel(kind, target)  kind in {rf, lgbm}, target in {abs, delta}; IDENTICAL features to lgbm_delta
    (features/build.py LGBM_FEATURES: SM10 and lags, rain sums, weather, soil temperature, time, site-normalized
    SM10, and the anchor block sm5_last (last trusted SM5 = the lagged SM5), hours_since, sm5_last_norm,
    dsm10_since_anchor) and IDENTICAL training rows (models.reconstructors.training_rows, development train
    split, seed 42). delta: predicts y_t - y_a and adds y_a; abs: predicts y_t directly.
    (lgbm + delta with the frozen hyperparameters is the existing lgbm_delta.)
ARX(p)   causal autoregressive model on SM5 increments with exogenous rain and SM10:
    dy_t = c + sum_{i=1..p} phi_i dy_{t-i} + b1 rain_1h_t + b2 rain_1h_{t-1} + b3 dsm10_1h_t + b4 dsm10_1h_{t-1}
    fitted by OLS on development train hours (complete lags only). Over a gap the recursion runs forward from
    the anchor with its own predicted increments; increments before the anchor come from trusted history
    (missing -> 0); exogenous inputs are observed values at or before each step (missing -> 0).
KalmanFilter(q, r)  causal local-level Kalman FILTER (not smoother): x_t = x_{t-1} + w (var q),
    y_t = x_t + v (var r), updated only on trusted hours; prediction for t from anchor a = filtered level at a.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features.build import LGBM_FEATURES, assemble, last_trusted_before, sm5_norm_stats
from models import reconstructors as R

SEED = 42


class TreeModel(R.Base):
    def __init__(self, kind: str, target: str, **params):
        self.kind, self.target, self.params = kind, target, params
        self.name = f"{kind}_{target}"

    def _new(self):
        if self.kind == "lgbm":            # identical LightGBM settings to lgbm_delta (seed, subsampling, ...)
            import lightgbm as lgb
            return lgb.LGBMRegressor(**R.LGBMDelta(**self.params).params)
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(random_state=SEED, n_jobs=R.N_JOBS, **self.params)

    def fit(self, stations, data=None):
        X, yd = data if data is not None else R.training_rows(stations, "train", np.random.default_rng(SEED))
        yt = yd if self.target == "delta" else yd + X["sm5_last"].to_numpy(np.float32)
        self.m = self._new()
        self.m.fit(self._x(X), yt)
        return self

    def _x(self, X):
        return X.fillna(-999) if self.kind == "rf" else X

    def predict_X(self, X):
        p = self.m.predict(self._x(X[LGBM_FEATURES]))
        return p + X["sm5_last"].to_numpy(float) if self.target == "delta" else p

    def predict_rows(self, st, trusted, tpos, apos):
        yt = np.where(trusted, st.y, np.nan)
        med5, iqr5 = sm5_norm_stats(pd.Series(yt, index=st.df.index))
        return self.predict_X(assemble(st.F, yt, tpos, apos, med5, iqr5))

    def reconstruct(self, st, trusted, pos):
        a = last_trusted_before(trusted, pos)
        out = np.full(len(pos), np.nan)
        ok = a >= 0
        out[ok] = self.predict_rows(st, trusted, pos[ok], a[ok])
        return np.clip(out, 0, 1)


def _exog(F: pd.DataFrame) -> np.ndarray:
    r = F["rain_1h"].to_numpy(float)
    d = F["dsm10_1h"].to_numpy(float)
    r1 = np.r_[np.nan, r[:-1]]
    d1 = np.r_[np.nan, d[:-1]]
    return np.nan_to_num(np.column_stack([r, r1, d, d1]), nan=0.0)


class ARX(R.Base):
    def __init__(self, p: int):
        self.p = int(p)
        self.name = f"arx_p{self.p}"

    def fit(self, stations):
        rows, ys = [], []
        for st in stations:
            y = np.where(st.trusted0, st.y, np.nan)
            dy = np.r_[np.nan, np.diff(y)]
            E = _exog(st.F)
            t = np.flatnonzero((st.split == "train") & st.eligible)
            t = t[t > self.p + 1]
            L = np.column_stack([dy[t - i] for i in range(1, self.p + 1)])
            ok = np.isfinite(dy[t]) & np.isfinite(L).all(1)
            rows.append(np.column_stack([np.ones(ok.sum()), L[ok], E[t[ok]]]))
            ys.append(dy[t[ok]])
        X, yv = np.vstack(rows), np.concatenate(ys)
        self.coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
        self.c, self.phi, self.beta = self.coef[0], self.coef[1:1 + self.p], self.coef[1 + self.p:]
        return self

    def predict_rows(self, st, trusted, tpos, apos):
        y = np.where(trusted, st.y, np.nan)
        dy = np.nan_to_num(np.r_[np.nan, np.diff(y)], nan=0.0)
        E = _exog(st.F)
        n = len(y)
        tpos, apos = np.asarray(tpos), np.asarray(apos)
        out = np.full(len(tpos), np.nan)
        steps = tpos - apos
        for grp in (steps <= 1, steps > 1):           # one-step rows vectorize cheaply; long gaps separately
            if not grp.any():
                continue
            ua, inv = np.unique(apos[grp], return_inverse=True)
            M = np.zeros(len(ua), int)
            np.maximum.at(M, inv, steps[grp])
            H = np.column_stack([dy[np.clip(ua - i, 0, None)] for i in range(self.p)])   # dy_a, dy_{a-1}, ...
            lev = y[ua].copy()
            P = np.full((len(ua), int(M.max())), np.nan)
            for s in range(1, int(M.max()) + 1):
                j = np.clip(ua + s, 0, n - 1)
                d = self.c + H @ self.phi + E[j] @ self.beta
                lev = lev + d
                P[:, s - 1] = lev
                H = np.column_stack([d, H[:, :-1]]) if self.p > 1 else d[:, None]
            out[grp] = P[inv, steps[grp] - 1]
        return out

    def reconstruct(self, st, trusted, pos):
        a = last_trusted_before(trusted, pos)
        out = np.full(len(pos), np.nan)
        ok = a >= 0
        out[ok] = self.predict_rows(st, trusted, pos[ok], a[ok])
        return np.clip(out, 0, 1)


class KalmanFilter(R.Base):
    def __init__(self, q: float, r: float):
        self.q, self.r = float(q), float(r)
        self.name = "kalman_filter"

    def fit(self, stations):
        return self

    def filtered(self, y, trusted, lo, hi):
        """Filtered level for positions [lo, hi) using trusted observations up to each position."""
        x, P = np.nan, np.nan
        out = np.full(hi - lo, np.nan)
        q, r = self.q, self.r
        for i, t in enumerate(range(lo, hi)):
            if np.isfinite(x):
                P = P + q
            if trusted[t] and np.isfinite(y[t]):
                if not np.isfinite(x):
                    x, P = y[t], r
                else:
                    K = P / (P + r)
                    x = x + K * (y[t] - x)
                    P = (1 - K) * P
            out[i] = x
        return out

    def predict_rows(self, st, trusted, tpos, apos):
        apos = np.asarray(apos)
        if not len(apos):
            return np.zeros(0)
        lo, hi = max(int(apos.min()) - 24 * 60, 0), int(apos.max()) + 1
        xf = self.filtered(st.y, trusted, lo, hi)
        return xf[apos - lo]

    def reconstruct(self, st, trusted, pos):
        a = last_trusted_before(trusted, pos)
        out = np.full(len(pos), np.nan)
        ok = a >= 0
        out[ok] = self.predict_rows(st, trusted, pos[ok], a[ok])
        return np.clip(out, 0, 1)
