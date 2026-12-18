"""Gap-dependent residual scale s(g) and normalized conformity scores.

The reconstructor's error grows with g = hours since the last trusted SM5 value, and is
several times larger after rain (wetting fronts). Scores are |r| / s(g, wet), with
s = median |r| per (gap, wet) cell (monotone non-decreasing in g), wet = rain > 0.2 mm in
the last 6 h at the target hour, estimated on development CALIBRATION data (clean,
2023-01..06). Interval half-width is q * s(g, wet). This is normalized split conformal; using it for both the
detector (exceedance, CUSUM) and repair intervals keeps one scale everywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features.build import assemble, sm5_norm_stats
from models.reconstructors import sample_gaps

GMAX = 72
WET_MM = 0.2


def calibration_residuals(model, stations, split: str = "calibrate", reps: int = 2, seed: int = 42):
    rng = np.random.default_rng(seed)
    rows = []
    for st in stations:
        tpos = np.repeat(np.flatnonzero((st.split == split) & st.eligible), reps)
        g = sample_gaps(rng, len(tpos), gmax=GMAX)
        apos = tpos - g
        ok = apos >= 0
        ok[ok] &= st.trusted0[apos[ok]]
        tpos, apos = tpos[ok], apos[ok]
        yhat = model.predict_rows(st, st.trusted0, tpos, apos)
        wet = np.nan_to_num(st.F["rain_6h"].to_numpy()[tpos], nan=0.0) > WET_MM
        rows.append(pd.DataFrame({"wban": st.wban, "g": tpos - apos, "wet": wet, "r": st.y[tpos] - yhat}))
    return pd.concat(rows, ignore_index=True)


def fit_scale(res: pd.DataFrame) -> np.ndarray:
    """s[wet, g], shape (2, GMAX+1); s[:, 0] unused. The wet row is never below the dry row."""
    dry = _fit_1d(res[~res.wet])
    wet = np.maximum(_fit_1d(res[res.wet]), dry)
    return np.vstack([dry, wet])


def _fit_1d(res: pd.DataFrame) -> np.ndarray:
    """Median |r| per gap, pooled into log-spaced gap bins, forced non-decreasing."""
    a = res.assign(ar=res.r.abs())
    bins = np.unique(np.round(np.geomspace(1, GMAX + 1, 14)).astype(int))
    s = np.full(GMAX + 1, np.nan)
    for lo, hi in zip(bins[:-1], bins[1:]):
        v = a.ar[(a.g >= lo) & (a.g < hi)]
        if len(v):
            s[lo:hi] = np.median(v)
    s[GMAX] = np.nanmax(s) if np.isnan(s[GMAX]) else s[GMAX]
    s = pd.Series(s).ffill().bfill().to_numpy()
    s = np.maximum.accumulate(s)
    return np.maximum(s, 1e-4)


def scale_at(s: np.ndarray, g, wet=False) -> np.ndarray:
    return s[np.asarray(wet, dtype=int), np.clip(np.asarray(g), 1, GMAX)]


def wet_mask(F: pd.DataFrame) -> np.ndarray:
    return np.nan_to_num(F["rain_6h"].to_numpy(), nan=0.0) > WET_MM
