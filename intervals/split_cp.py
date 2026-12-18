"""Static split conformal on normalized scores (conventional behaviour, but gap/rain-normalized).
Half-width at an hour with gap g and wet flag w: q * s(g, w) (intervals/scale.py)."""
from __future__ import annotations

import numpy as np

from intervals.aci import split_q
from intervals.scale import scale_at


class SplitCP:
    def __init__(self, cal_scores: np.ndarray, alpha: float = 0.10):
        self.q = split_q(cal_scores, alpha)

    def halfwidth(self, scale, g, wet) -> np.ndarray:
        return self.q * scale_at(scale, g, wet)
