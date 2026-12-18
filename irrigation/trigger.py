"""Threshold irrigation trigger (E9).

Threshold: 30th percentile of the station's own SM5 over its first 30 days with data in the
calibrate split (2023-01..), raw observed values, no labels (causal with respect to the test
windows, which start 2023-07). The same threshold is used for truth and for every policy.
Event: the series is below the threshold and no event in the previous `refractory` hours.
Missing / abstained values (NaN) never trigger.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PCT = 30
FIRST_DAYS = 30
REFRACTORY = 24
DOSE_MM = 25.0


def threshold(sm5_raw: pd.Series, calib_start="2023-01-01") -> float:
    s = sm5_raw[sm5_raw.index >= pd.Timestamp(calib_start)].dropna()
    s = s[(s >= 0) & (s <= 1)]
    if s.empty:
        return np.nan
    first = s[s.index < s.index[0] + pd.Timedelta(days=FIRST_DAYS)]
    return float(np.percentile(first, PCT))


def events(y: np.ndarray, thr: float, refractory: int = REFRACTORY) -> np.ndarray:
    """Positions of irrigation events."""
    below = np.isfinite(y) & (y < thr)
    out, last = [], -10**9
    for i in np.flatnonzero(below):
        if i - last >= refractory:
            out.append(i)
            last = i
    return np.array(out, int)
