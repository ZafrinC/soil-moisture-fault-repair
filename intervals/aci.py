"""Adaptive Conformal Inference (Gibbs & Candes, 2021) on normalized scores.

alpha_{t+1} = alpha_t + gamma * (alpha - err_t), err_t = 1{score_t > q_t}
q_t = empirical (1 - alpha_t)(1 + 1/n) quantile of the calibration scores
(q = inf when alpha_t <= 0, q = 0 when alpha_t >= 1).
In this project alpha_t is updated only on hours the detector does NOT alarm on.
"""
from __future__ import annotations

import numpy as np


class ACI:
    def __init__(self, cal_scores: np.ndarray, alpha: float = 0.10, gamma: float = 0.005):
        self.cal = np.sort(np.asarray(cal_scores, dtype=float))
        self.n = len(self.cal)
        self.alpha = alpha
        self.gamma = gamma
        self.alpha_t = alpha

    def q(self) -> float:
        if self.alpha_t <= 0:
            return np.inf
        if self.alpha_t >= 1:
            return 0.0
        lev = min(1.0, (1 - self.alpha_t) * (1 + 1 / self.n))
        return float(self.cal[min(self.n - 1, int(np.ceil(lev * self.n)) - 1)])

    def update(self, err: bool) -> None:
        self.alpha_t += self.gamma * (self.alpha - float(err))


def split_q(cal_scores: np.ndarray, alpha: float = 0.10) -> float:
    """Static split-conformal quantile (no adaptation)."""
    c = np.sort(np.asarray(cal_scores, dtype=float))
    n = len(c)
    return float(c[min(n - 1, int(np.ceil((1 - alpha) * (n + 1))) - 1)])
