"""conventional rules detector: missing/non-finite, out of [0, 1], |dy| > 0.01 per step,
constant run >= 9 hours. Works on the observed (possibly faulty) SM5 series only."""
from __future__ import annotations

import numpy as np

BASELINE_RULES = {"max_step": 0.01, "const_run": 9}


def missing(y: np.ndarray) -> np.ndarray:
    return ~np.isfinite(y) | (y < 0) | (y > 1)


def const_run_length(y: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Number of consecutive hours (including t) with the same value as t."""
    n = len(y)
    run = np.ones(n, dtype=int)
    same = np.zeros(n, dtype=bool)
    same[1:] = np.isfinite(y[1:]) & np.isfinite(y[:-1]) & (np.abs(y[1:] - y[:-1]) <= tol)
    for i in range(1, n):
        if same[i]:
            run[i] = run[i - 1] + 1
    return run


def rules(y: np.ndarray, max_step: float = 0.01, const_run: int = 9) -> np.ndarray:
    d = np.full(len(y), np.nan)
    d[1:] = y[1:] - y[:-1]
    step = np.abs(np.nan_to_num(d, nan=0.0)) > max_step
    flat = const_run_length(y) >= const_run
    return missing(y) | step | flat
