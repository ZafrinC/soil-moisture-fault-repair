"""Fault-window placement shared by the tuning and test fault families.

place_windows() picks non-overlapping windows that cover ~`coverage` of the
candidate eligible hours. Each window starts after >= `min_history` consecutive
eligible hours that are not inside another window.
"""
from __future__ import annotations

import numpy as np


def place_windows(eligible: np.ndarray, candidate: np.ndarray, lengths: list[int],
                  rng: np.random.Generator, coverage: float = 0.10, min_history: int = 24,
                  max_tries: int = 20000) -> list[tuple[int, int]]:
    """Return a sorted list of (start, length) in array positions.

    eligible  : bool array, hour usable as truth/history
    candidate : bool array, hours where a window may lie (e.g. tune split, scored test hours)
    lengths   : window lengths to draw from (uniform)
    """
    n = len(eligible)
    target = coverage * float((eligible & candidate).sum())
    busy = np.zeros(n, dtype=bool)          # window hours + their protected history
    ok_hist = np.convolve(eligible.astype(int), np.ones(min_history, int), "full")[:n]
    # ok_hist[i] = number of eligible hours in [i-min_history+1, i]; history for start s is ok_hist[s-1]
    cand_idx = np.flatnonzero(candidate)
    out: list[tuple[int, int]] = []
    covered = 0.0
    tries = 0
    while covered < target and tries < max_tries:
        tries += 1
        L = int(rng.choice(lengths))
        s = int(rng.choice(cand_idx))
        e = s + L
        if s < min_history or e > n or not candidate[s:e].all():
            continue
        if ok_hist[s - 1] < min_history:
            continue
        if busy[s - min_history:e].any():
            continue
        busy[s - min_history:e] = True
        out.append((s, L))
        covered += float(eligible[s:e].sum())
    return sorted(out)


def mask_from_windows(n: int, windows: list[tuple[int, int]]) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for s, L in windows:
        m[s:s + L] = True
    return m
