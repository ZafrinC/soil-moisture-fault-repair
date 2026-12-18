"""Flagit-like causal rules (after Dorigo et al., 2013, ISMN quality flags):
  spike/break : relative 1 h change > tau_jump with no rain in the last 6 h
  plateau     : >= plateau_h consecutive hours with no change and no rain
  plus missing / out of range.
Dorigo's spike test looks one step ahead; this version is causal."""
from __future__ import annotations

import numpy as np

from detectors.crossdepth import RAIN_EPS
from detectors.rules import const_run_length, missing


def flagit_like(y: np.ndarray, rain6: np.ndarray, tau_jump: float = 0.15, plateau_h: int = 12) -> np.ndarray:
    prev = np.full(len(y), np.nan)
    prev[1:] = y[:-1]
    rel = np.abs(y - prev) / np.maximum(np.nan_to_num(prev, nan=1.0), 0.01)
    dry = np.nan_to_num(rain6, nan=0.0) < RAIN_EPS
    jump = (np.nan_to_num(rel, nan=0.0) > tau_jump) & dry
    plateau = (const_run_length(y) >= plateau_h) & dry
    return missing(y) | jump | plateau


def flagit_like_v3(y: np.ndarray, rain6: np.ndarray, tau_rel: float = 0.1, delta_abs: float = 0.005,
                   plateau_h: int = 24) -> np.ndarray:
    """hybrid-v3 plausibility rules (B10): the relative jump test gets an absolute floor tied to sensor
    resolution, |dSM5| > max(tau_rel * SM5_{t-1}, delta_abs) with no rain in 6 h; plateau = constant run
    >= plateau_h h with no rain in 6 h; plus missing / out of range. (The v2 test is equivalent to
    delta_abs = 0.001, because it divides by max(SM5_{t-1}, 0.01).)"""
    prev = np.full(len(y), np.nan)
    prev[1:] = y[:-1]
    dy = np.abs(y - prev)
    thr = np.maximum(tau_rel * np.nan_to_num(prev, nan=np.inf), delta_abs)
    dry = np.nan_to_num(rain6, nan=0.0) < RAIN_EPS
    jump = np.nan_to_num(dy, nan=0.0) > thr
    jump &= dry
    plateau = (const_run_length(y) >= plateau_h) & dry
    return missing(y) | jump | plateau
