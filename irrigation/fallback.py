"""Fallback for unresolved hours in the irrigation simulation (methods.tex, Irrigation impact).

An hour the policy leaves unresolved (status ABSTAIN, value NaN) is given the last *trusted*
value: the most recent earlier hour the policy kept unchanged (status KEEP, i.e. not alarmed)
whose observed reading is finite and in [0, 1]. Repaired values are never used as the fallback
(repairs do not feed back into history). Before the first trusted hour the value stays NaN (no
decision). Hours with status KEEP or REPAIR are left as they are, so the 'none' policy (all KEEP)
is unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from policy.gate import ABSTAIN, KEEP


def last_trusted(obs: np.ndarray, status: np.ndarray) -> np.ndarray:
    """Value of the most recent trusted hour strictly before each hour (NaN if none)."""
    obs = np.asarray(obs, float)
    trusted = (np.asarray(status) == KEEP) & np.isfinite(obs) & (obs >= 0) & (obs <= 1)
    s = pd.Series(np.where(trusted, obs, np.nan)).ffill().shift(1)
    return s.to_numpy(float)


def fill_unresolved(y: np.ndarray, status: np.ndarray, obs: np.ndarray) -> np.ndarray:
    y = np.asarray(y, float).copy()
    m = np.asarray(status) == ABSTAIN
    y[m] = last_trusted(obs, status)[m]
    return y
