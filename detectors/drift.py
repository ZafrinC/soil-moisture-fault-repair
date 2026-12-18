"""Cross-depth drift statistic for the hybrid-v2 drift component.

d_t      = SM5_t - SM10_t (observed)
base_t   = median of d over the trailing 7 days, hours t-168 .. t-1 (causal), using only
           hours that are finite and not flagged by the plausibility rules; >= 72 such hours
z_t      = (d_t - base_t) / MAD, MAD = 1.4826 * median |dev - median(dev)| of the same
           deviation on CLEAN development-calibrate data (pooled over development stations)
A slow drift of SM5 relative to SM10 moves z away from 0 over hours, which a CUSUM picks up.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WIN = 168
MIN_PERIODS = 72


def deviation(y: np.ndarray, sm10: np.ndarray, flagged: np.ndarray | None = None) -> np.ndarray:
    d = np.asarray(y, float) - np.asarray(sm10, float)
    hist = d.copy()
    if flagged is not None:
        hist[flagged] = np.nan
    base = pd.Series(hist).shift(1).rolling(WIN, min_periods=MIN_PERIODS).median().to_numpy()
    return d - base


def mad_scale(devs: list[np.ndarray]) -> float:
    v = np.concatenate([x[np.isfinite(x)] for x in devs])
    return float(1.4826 * np.median(np.abs(v - np.median(v))))
