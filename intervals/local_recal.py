"""Local recalibration (E3 arm): split conformal whose quantile comes from the first k days of
the held-out window instead of the development calibration set. Those k days are excluded from
scoring for this arm. Scores are normalized exactly as in development (intervals/scale.py)."""
from __future__ import annotations

import numpy as np

from intervals.aci import split_q
from intervals.scale import scale_at
from models.reconstructors import sample_gaps

KS = (3, 7, 14)


def local_scores(predict_rows, y: np.ndarray, trusted: np.ndarray, wet: np.ndarray, lo: int, k_days: int,
                 scale: np.ndarray, rng: np.random.Generator, reps: int = 4, gmax: int = 72) -> np.ndarray:
    """Normalized |residual| scores at pseudo-gaps inside [lo, lo + 24 k_days): every trusted hour is a
    target, anchors drawn with the development gap distribution, anchors trusted and >= lo - 24*0
    (history before the window may be used; it precedes the window and is causal)."""
    hi = lo + 24 * k_days
    t = np.repeat(np.flatnonzero(trusted[lo:hi]) + lo, reps)
    g = sample_gaps(rng, len(t), gmax=gmax)
    a = t - g
    ok = a >= 0
    ok[ok] &= trusted[a[ok]]
    t, a = t[ok], a[ok]
    if not len(t):
        return np.array([])
    r = y[t] - predict_rows(t, a)
    return np.abs(r) / scale_at(scale, t - a, wet[t])


class LocalRecal:
    def __init__(self, scores: np.ndarray, alpha: float = 0.10):
        self.n = len(scores)
        self.q = split_q(scores, alpha) if self.n else np.inf

    def halfwidth(self, scale, g, wet):
        return self.q * scale_at(scale, g, wet)
