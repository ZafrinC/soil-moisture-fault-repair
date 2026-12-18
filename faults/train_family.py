"""Tuning fault family. Used ONLY for tuning on development data.

# ROLE: tuning

Faults act on a float array y (SM5, m3/m3) inside a window [s, s+L) and return a
corrupted copy. Values are clipped to [0, 1] except for the missing gap (NaN).
Types and ranges:
  drift   linear drift, total 0.005-0.06 over 12 h (slope scaled to window length)
  noise   Gaussian noise, SD 0.01-0.03
  spike   +/- spike 0.05-0.10 for 1 h (first hour of the window)
  stuck   hold the value at window start for the window (12 h by default)
  gap     missing values (NaN) for the window (12 h by default)
"""
from __future__ import annotations

import numpy as np

TYPES = ("drift", "noise", "spike", "stuck", "gap")
DEFAULT_LEN = 12


def apply(y: np.ndarray, s: int, L: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    out = y.astype(float).copy()
    seg = slice(s, s + L)
    if kind == "gap":
        out[seg] = np.nan
        return out
    if kind == "drift":
        total = rng.uniform(0.005, 0.06) * (L / 12.0) * rng.choice([-1, 1])
        out[seg] = out[seg] + np.linspace(total / L, total, L)
    elif kind == "noise":
        out[seg] = out[seg] + rng.normal(0, rng.uniform(0.01, 0.03), L)
    elif kind == "spike":
        out[s] = out[s] + rng.uniform(0.05, 0.10) * rng.choice([-1, 1])
    elif kind == "stuck":
        out[seg] = out[s]
    else:
        raise ValueError(kind)
    return np.clip(out, 0.0, 1.0)


def inject(y: np.ndarray, windows: list[tuple[int, int]], rng: np.random.Generator,
           types=TYPES) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Inject one fault per window (type drawn uniformly). Returns the corrupted series,
    an int label array (0 = clean, k = 1 + index of the fault type on corrupted hours)
    and a list of window records."""
    out = y.astype(float).copy()
    lab = np.zeros(len(y), dtype=int)
    recs = []
    for s, L in windows:
        kind = str(rng.choice(types))
        new = apply(out, s, L, kind, rng)
        seg = slice(s, s + L)
        changed = ~np.isclose(new[seg], out[seg], atol=1e-12, equal_nan=True) | (np.isnan(new[seg]) & ~np.isnan(out[seg]))
        if kind in ("drift", "noise", "stuck", "gap"):
            changed[:] = True       # the whole window is faulty even where the change is tiny
        lab[s:s + L][changed] = 1 + TYPES.index(kind)
        out = new
        recs.append({"start": s, "length": L, "type": kind})
    return out, lab, recs
