"""Cross-depth plausibility (after the NOAA NIDIS / NCSMMN QC guidance logic):
flag a 5 cm change larger than a threshold when there was no rain in the last 6 h
AND the 10 cm sensor does not move in the same direction over the same horizon.
Two horizons: 1 h (jumps, spikes) and 6 h (faster drifts)."""
from __future__ import annotations

import numpy as np

RAIN_EPS = 0.2      # mm in 6 h counted as "no rain"
SM10_MOVE = 0.001   # m3/m3: smallest SM10 change counted as movement


def _delta(x: np.ndarray, k: int) -> np.ndarray:
    d = np.full(len(x), np.nan)
    d[k:] = x[k:] - x[:-k]
    return d


def crossdepth(y: np.ndarray, sm10: np.ndarray, rain6: np.ndarray,
               thr1: float = 0.02, thr6: float = np.inf) -> np.ndarray:
    dry = np.nan_to_num(rain6, nan=0.0) < RAIN_EPS
    out = np.zeros(len(y), dtype=bool)
    for k, thr in ((1, thr1), (6, thr6)):
        if not np.isfinite(thr):
            continue
        d5, d10 = _delta(y, k), _delta(sm10, k)
        big = np.abs(np.nan_to_num(d5, nan=0.0)) > thr
        same_dir = (np.sign(np.nan_to_num(d5)) == np.sign(np.nan_to_num(d10))) & \
                   (np.abs(np.nan_to_num(d10)) >= SM10_MOVE)
        out |= big & dry & ~same_dir
    return out
