"""Input faults for E5: corrupt the detector's own inputs.

Acts on a copy of the processed station frame (raw columns), so every derived feature
(SM10 lags, rain sums, cross-depth, drift) sees the corrupted input.
  sm10_stuck   SOIL_MOISTURE_10 held at the window-start value
  sm10_drift   SOIL_MOISTURE_10 + linear drift, |total| ~ U(0.02, 0.06)
  rain_zero    P_CALC set to 0 (blocked gauge)
  rain_false   P_CALC gets 2-10 mm spread over 1-3 h at the window start (false rain)
  tair_bias    T_HR_AVG + b, |b| ~ U(2, 5) degC
Windows: 24, 48 or 96 h, placed like the SM5 faults (faults/placement.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TYPES = ("sm10_stuck", "sm10_drift", "rain_zero", "rain_false", "tair_bias")
LENGTHS = (24, 48, 96)
COL = {"sm10_stuck": "SOIL_MOISTURE_10", "sm10_drift": "SOIL_MOISTURE_10", "rain_zero": "P_CALC",
       "rain_false": "P_CALC", "tair_bias": "T_HR_AVG"}


def apply(df: pd.DataFrame, s: int, L: int, kind: str, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    c = out.columns.get_loc(COL[kind])
    v = out.iloc[:, c].to_numpy(dtype=float).copy()
    seg = slice(s, s + L)
    if kind == "sm10_stuck":
        v[seg] = v[s]
    elif kind == "sm10_drift":
        v[seg] = np.clip(v[seg] + np.linspace(0, rng.uniform(0.02, 0.06) * rng.choice([-1, 1]), L), 0, 1)
    elif kind == "rain_zero":
        v[seg] = np.where(np.isnan(v[seg]), np.nan, 0.0)
    elif kind == "rain_false":
        k = int(rng.integers(1, 4))
        v[s:s + k] = np.nan_to_num(v[s:s + k]) + rng.uniform(2, 10) / k
    elif kind == "tair_bias":
        v[seg] = v[seg] + rng.uniform(2, 5) * rng.choice([-1, 1])
    else:
        raise ValueError(kind)
    out.iloc[:, c] = v.astype(out.dtypes.iloc[c])
    return out


def inject(df: pd.DataFrame, windows, rng: np.random.Generator, types=TYPES):
    """windows: [(start, length)]; one random input-fault type per window.
    Returns (corrupted frame, int label over hours (1 + TYPES index), records)."""
    lab = np.zeros(len(df), int)
    recs = []
    for s, L in windows:
        kind = str(rng.choice(types))
        df = apply(df, s, L, kind, rng)
        lab[s:s + L] = 1 + TYPES.index(kind)
        recs.append({"start": s, "length": L, "type": kind})
    return df, lab, recs
