"""5 cm soil-moisture reconstructors.

Interface:
    m.fit(stations)                        stations: list[Station] (development stations only)
    m.reconstruct(st, trusted, pos) -> ŷ   values at positions `pos`, given the trust mask

`trusted` is the bool array of SM5 hours the method may read as history (eligible and
not masked/alarmed). Causal methods use only trusted values before each target hour;
methods marked causal=False (linear_interp, kalman, saits, brits) also look ahead and
are reported as offline baselines.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from data import splits
from features.build import (LGBM_FEATURES, RF_NOLAG_FEATURES, assemble, last_trusted_before,
                            sm5_norm_stats, station_frame)

SEED = 42
N_JOBS = int(__import__('os').environ.get('SMFR_NJOBS', '-1'))   # set by experiments.common.low_priority


@dataclass
class Station:
    wban: str
    df: pd.DataFrame
    split: np.ndarray = field(init=False)
    F: pd.DataFrame = field(init=False)
    y: np.ndarray = field(init=False)            # SM5 truth where elig_sm5 else NaN
    eligible: np.ndarray = field(init=False)     # both depths eligible (scorable target)
    trusted0: np.ndarray = field(init=False)     # SM5 usable as history before any masking

    def __post_init__(self):
        self.split = splits.assign_split(self.df.index).to_numpy()
        self.F = station_frame(self.df)
        self.trusted0 = self.df["elig_sm5"].to_numpy()
        self.y = np.where(self.trusted0, self.df["SOIL_MOISTURE_5"].to_numpy(), np.nan)
        self.eligible = self.df["eligible"].to_numpy()


# ------------------------------------------------------------------ helpers
def sample_gaps(rng: np.random.Generator, n: int, p_one: float = 0.3, gmax: int = 72) -> np.ndarray:
    """Gap lengths for training rows: 30% one-step, else log-uniform on [2, gmax]."""
    g = np.exp(rng.uniform(np.log(2), np.log(gmax + 0.999), n)).astype(int)
    g[rng.random(n) < p_one] = 1
    return g


def training_rows(stations: list[Station], split: str, rng: np.random.Generator, reps: int = 2):
    Xs, ys = [], []
    for st in stations:
        tpos = np.flatnonzero((st.split == split) & st.eligible)
        tpos = np.repeat(tpos, reps)
        g = sample_gaps(rng, len(tpos))
        apos = tpos - g
        ok = (apos >= 0)
        ok[ok] &= st.trusted0[apos[ok]]
        tpos, apos = tpos[ok], apos[ok]
        med5, iqr5 = sm5_norm_stats(pd.Series(st.y, index=st.df.index))
        X = assemble(st.F, st.y, tpos, apos, med5, iqr5)
        Xs.append(X)
        ys.append(st.y[tpos] - st.y[apos])
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys).astype("float32")


class Base:
    name = "base"
    causal = True

    def fit(self, stations: list[Station]) -> "Base":
        return self

    def reconstruct(self, st: Station, trusted: np.ndarray, pos: np.ndarray) -> np.ndarray:
        raise NotImplementedError


# ------------------------------------------------------------------ simple baselines
class LOCF(Base):
    name = "locf"

    def reconstruct(self, st, trusted, pos):
        a = last_trusted_before(trusted, pos)
        out = np.full(len(pos), np.nan)
        out[a >= 0] = st.y[a[a >= 0]]
        return out


class TrainMean(Base):
    name = "mean"

    def fit(self, stations):
        self.mu = {st.wban: float(np.nanmean(st.y[st.split == "train"])) for st in stations}
        return self

    def reconstruct(self, st, trusted, pos):
        mu = self.mu.get(st.wban, np.nan)
        if np.isnan(mu):      # unseen station: causal mean of its own trusted history
            a = np.cumsum(np.where(trusted, np.nan_to_num(st.y), 0.0))
            c = np.cumsum(trusted)
            return np.where(c[pos - 1] > 0, a[pos - 1] / np.maximum(c[pos - 1], 1), np.nan)
        return np.full(len(pos), mu)


class LinearInterp(Base):
    name = "linear_interp"
    causal = False   # uses the first trusted value AFTER the gap

    def reconstruct(self, st, trusted, pos):
        s = pd.Series(np.where(trusted, st.y, np.nan))
        return s.interpolate(method="linear", limit_area="inside").to_numpy()[pos]


class Kalman(Base):
    """Local-level model (statsmodels UnobservedComponents), Kalman smoother.
    Parameters are estimated on the station's train-period SM5; smoothing runs over the
    target year with masked hours set to NaN. Non-causal (smoother)."""
    name = "kalman"
    causal = False

    def fit(self, stations):
        from statsmodels.tsa.statespace.structural import UnobservedComponents
        self.params = {}
        for st in stations:
            y = st.y[st.split == "train"][-24 * 365:]
            res = UnobservedComponents(y, level="llevel").fit(disp=False)
            self.params[st.wban] = res.params
        self._pooled = np.median(np.vstack(list(self.params.values())), axis=0)
        return self

    def reconstruct(self, st, trusted, pos):
        from statsmodels.tsa.statespace.structural import UnobservedComponents
        lo, hi = max(pos.min() - 24 * 30, 0), min(pos.max() + 24 * 30, len(st.y))
        y = np.where(trusted, st.y, np.nan)[lo:hi]
        mod = UnobservedComponents(y, level="llevel")
        res = mod.smooth(self.params.get(st.wban, self._pooled))
        return np.asarray(res.smoothed_state[0])[pos - lo]


class KNN(Base):
    """KNNImputer (k=5) on the current covariates, fitted on development train rows.
    Uses only values at t (no 5 cm history), so it is causal."""
    name = "knn"
    COLS = ["sm10", "st5", "st10", "t_air", "rh", "solar", "rain_24h", "doy_sin", "doy_cos",
            "hour_sin", "hour_cos"]

    def fit(self, stations, n_fit: int = 40000):
        from sklearn.impute import KNNImputer
        rng = np.random.default_rng(SEED)
        rows = []
        for st in stations:
            m = (st.split == "train") & st.eligible
            X = st.F.loc[m, self.COLS].copy()
            X.insert(0, "sm5", st.y[m])
            rows.append(X)
        X = pd.concat(rows, ignore_index=True)
        X = X.iloc[rng.choice(len(X), min(n_fit, len(X)), replace=False)]
        self.mu, self.sd = X.mean(), X.std().replace(0, 1)
        self.imp = KNNImputer(n_neighbors=5).fit(((X - self.mu) / self.sd).to_numpy())
        return self

    def reconstruct(self, st, trusted, pos):
        X = st.F.iloc[pos][self.COLS].copy()
        X.insert(0, "sm5", np.nan)
        Z = ((X - self.mu) / self.sd).to_numpy()
        out = self.imp.transform(Z)[:, 0]
        return out * self.sd["sm5"] + self.mu["sm5"]


class RFNoLag(Base):
    """conventional baseline: random forest, 200 trees, weather + soil temperature only."""
    name = "rf_nolag"

    def fit(self, stations):
        from sklearn.ensemble import RandomForestRegressor
        X = pd.concat([st.F.loc[(st.split == "train") & st.eligible, RF_NOLAG_FEATURES]
                       for st in stations], ignore_index=True)
        y = np.concatenate([st.y[(st.split == "train") & st.eligible] for st in stations])
        self.m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=N_JOBS,
                                       random_state=SEED).fit(X.fillna(-999), y)
        return self

    def reconstruct(self, st, trusted, pos):
        return self.m.predict(st.F.iloc[pos][RF_NOLAG_FEATURES].fillna(-999))


# ------------------------------------------------------------------ proposed
class LGBMDelta(Base):
    """Predicts y_t - y_anchor from causal features (features/build.py)."""
    name = "lgbm_delta"

    def __init__(self, num_leaves=31, learning_rate=0.05, n_estimators=500, name=None, **kw):
        self.params = dict(num_leaves=num_leaves, learning_rate=learning_rate,
                           n_estimators=n_estimators, min_child_samples=50, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.9, random_state=SEED,
                           verbose=-1, n_jobs=N_JOBS, **kw)
        if name:
            self.name = name

    def fit(self, stations, data=None):
        X, y = data if data is not None else training_rows(stations, "train", np.random.default_rng(SEED))
        self.m = lgb.LGBMRegressor(**self.params).fit(X, y)
        return self

    def predict_rows(self, st, trusted, tpos, apos):
        med5, iqr5 = sm5_norm_stats(pd.Series(np.where(trusted, st.y, np.nan), index=st.df.index))
        X = assemble(st.F, np.where(trusted, st.y, np.nan), tpos, apos, med5, iqr5)
        return st.y[apos] + self.m.predict(X)

    def reconstruct(self, st, trusted, pos):
        a = last_trusted_before(trusted, pos)
        out = np.full(len(pos), np.nan)
        ok = a >= 0
        out[ok] = self.predict_rows(st, trusted, pos[ok], a[ok])
        return np.clip(out, 0, 1)


# ------------------------------------------------------------------ deep (PyPOTS)
DEEP_COLS = ["SOIL_MOISTURE_5", "SOIL_MOISTURE_10", "SOIL_TEMP_5", "SOIL_TEMP_10",
             "T_HR_AVG", "RH_HR_AVG", "SOLARAD", "P_CALC"]


class _PyPOTS(Base):
    causal = False   # bidirectional within a window
    n_steps = 96

    def _matrix(self, st, sm5):
        M = st.df[DEEP_COLS].to_numpy(dtype="float32").copy()
        M[:, 0] = sm5
        M[:, 1] = np.where(st.df["elig_sm10"].to_numpy(), M[:, 1], np.nan)
        return (M - self.mu) / self.sd

    def _windows(self, st, split, stride):
        sm5 = st.y.astype("float32")
        M = self._matrix(st, sm5)
        idx = np.flatnonzero(st.split == split)
        starts = range(idx.min(), idx.max() - self.n_steps + 2, stride)
        W = np.stack([M[s:s + self.n_steps] for s in starts])
        keep = np.isfinite(W[:, :, 0]).mean(axis=1) > 0.5
        return W[keep]

    def fit(self, stations):
        A = np.vstack([st.df.loc[st.split == "train", DEEP_COLS].to_numpy(dtype="float64") for st in stations])
        self.mu = np.nanmean(A, axis=0).astype("float32")
        self.sd = np.nanstd(A, axis=0).astype("float32")
        self.sd[self.sd == 0] = 1
        X = np.vstack([self._windows(st, "train", 24) for st in stations])
        self.model = self._build()
        self.model.fit({"X": X})
        return self

    def reconstruct(self, st, trusted, pos):
        sm5 = np.where(trusted, st.y, np.nan).astype("float32")
        M = self._matrix(st, sm5)
        lo = pos.min() - pos.min() % self.n_steps
        hi = pos.max() + 1
        starts = np.arange(lo, hi, self.n_steps)
        starts = starts[starts + self.n_steps <= len(M)]
        W = np.stack([M[s:s + self.n_steps] for s in starts])
        imp = self.model.predict({"X": W})["imputation"]
        full = np.full(len(M), np.nan, dtype="float32")
        for s, w in zip(starts, imp):
            full[s:s + self.n_steps] = w[:, 0]
        return full[pos] * self.sd[0] + self.mu[0]


class SAITSModel(_PyPOTS):
    name = "saits"

    def _build(self):
        from pypots.imputation import SAITS
        return SAITS(n_steps=self.n_steps, n_features=len(DEEP_COLS), n_layers=2, d_model=64,
                     n_heads=4, d_k=16, d_v=16, d_ffn=128, dropout=0.1, epochs=30, batch_size=64,
                     device="cpu", saving_path=None)


class BRITSModel(_PyPOTS):
    name = "brits"

    def _build(self):
        from pypots.imputation import BRITS
        return BRITS(n_steps=self.n_steps, n_features=len(DEEP_COLS), rnn_hidden_size=64,
                     epochs=30, batch_size=64, device="cpu", saving_path=None)
