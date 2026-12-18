"""Test fault family. SCORING ONLY: never import from tuning code
(tests/test_no_leak.py enforces this).

Types (window [s, s+L)):
  exp_drift        y + A (exp(3 i/L) - 1) / (exp(3) - 1), |A| ~ U(0.01, 0.08), random sign
  offset           y + b, |b| ~ U(0.02, 0.08): step bias that persists to the window end
  gain             y * g, g ~ U(0.7, 1.3) excluding (0.9, 1.1)
  saturation       min(y, P), P = q-th percentile (q ~ U(0.5, 0.8)) of the station's eligible SM5
                   in the 30 days before s (causal site percentile)
  dropout          24 h window, a random 30-60% of hours set missing
  rain_coincident  exp_drift / offset / gain whose window starts 0-3 h after a rain hour
                   (rain >= 0.5 mm in 1 h)
  correlated       exp_drift / offset / gain applied identically to SM5 AND SM10
  stuck_last_24    value held at the last pre-window reading for 24 h
  stuck_last_48    value held at the last pre-window reading for 48 h
  stuck_jitter     held at the last pre-window reading, +/- one sensor resolution step
                   (0.001 m3/m3, USCRN reporting resolution) of random jitter each hour
  stuck_constant   held at an arbitrary constant ~ U(0.02, 0.50), unrelated to the reading
Labels mark the SM5 hours whose value was actually altered (or set missing).
"""
from __future__ import annotations

import numpy as np

TYPES = ("exp_drift", "offset", "gain", "saturation", "dropout", "rain_coincident", "correlated",
         "stuck_last_24", "stuck_last_48", "stuck_jitter", "stuck_constant")
FIXED_LEN = {"dropout": 24, "stuck_last_24": 24, "stuck_last_48": 48}
RESOLUTION = 0.001
BASE_FOR_COMPOUND = ("exp_drift", "offset", "gain")
LENGTHS = (6, 12, 24, 48)
RAIN_MM = 0.5


def _sign(rng):
    return rng.choice([-1.0, 1.0])


def apply(y: np.ndarray, s: int, L: int, kind: str, rng: np.random.Generator,
          magnitude: float | None = None) -> np.ndarray:
    out = np.asarray(y, float).copy()
    seg = slice(s, s + L)
    i = np.arange(1, L + 1)
    if kind == "exp_drift":
        A = (magnitude if magnitude is not None else rng.uniform(0.01, 0.08)) * _sign(rng)
        out[seg] += A * (np.exp(3 * i / L) - 1) / (np.exp(3) - 1)
    elif kind == "offset":
        out[seg] += (magnitude if magnitude is not None else rng.uniform(0.02, 0.08)) * _sign(rng)
    elif kind == "gain":
        if magnitude is not None:
            g = magnitude if rng.random() < 0.5 else 1 / magnitude
        else:
            g = rng.uniform(0.7, 0.9) if rng.random() < 0.5 else rng.uniform(1.1, 1.3)
        out[seg] *= g
    elif kind == "saturation":
        q = magnitude if magnitude is not None else rng.uniform(0.5, 0.8)
        hist = out[max(0, s - 720):s]
        hist = hist[np.isfinite(hist)]
        if len(hist) >= 24:
            out[seg] = np.minimum(out[seg], np.quantile(hist, q))
    elif kind in ("stuck_last_24", "stuck_last_48", "stuck_jitter"):
        prev = out[:s][np.isfinite(out[:s])]
        v = prev[-1] if len(prev) else out[s]
        out[seg] = v
        if kind == "stuck_jitter":
            out[seg] = v + RESOLUTION * rng.choice([-1.0, 0.0, 1.0], L)
    elif kind == "stuck_constant":
        out[seg] = magnitude if magnitude is not None else rng.uniform(0.02, 0.50)
    elif kind == "dropout":
        f = magnitude if magnitude is not None else rng.uniform(0.3, 0.6)
        k = int(round(f * L))
        out[s + rng.choice(L, k, replace=False)] = np.nan
    else:
        raise ValueError(kind)
    return np.where(np.isnan(out), np.nan, np.clip(out, 0.0, 1.0))


def place(eligible: np.ndarray, candidate: np.ndarray, rain1: np.ndarray, rng: np.random.Generator,
          types=TYPES, coverage: float = 0.10, min_history: int = 24, max_tries: int = 40000,
          lengths=None):
    """Non-overlapping windows covering ~coverage of candidate eligible hours, each after
    >= min_history eligible hours; type drawn uniformly per window. rain_coincident windows
    start 0-3 h after a rain hour. Returns sorted [(start, length, type)]."""
    n = len(eligible)
    target = coverage * float((eligible & candidate).sum())
    ok_hist = np.convolve(eligible.astype(int), np.ones(min_history, int), "full")[:n]
    cand = np.flatnonzero(candidate)
    rain = np.flatnonzero(np.nan_to_num(rain1, nan=0.0) >= RAIN_MM)
    rain_starts = np.unique(np.concatenate([rain + d for d in range(0, 4)]))
    rain_starts = rain_starts[(rain_starts < n)]
    rain_starts = rain_starts[candidate[rain_starts]]
    busy = np.zeros(n, bool)
    out, covered, tries = [], 0.0, 0
    while covered < target and tries < max_tries:
        tries += 1
        kind = str(rng.choice(types))
        if lengths is not None:          # severity grid: fixed durations for every type
            L = int(rng.choice(lengths))
        else:
            L = FIXED_LEN.get(kind) or int(rng.choice(LENGTHS))
        if kind == "rain_coincident":
            if not len(rain_starts):
                continue
            s = int(rng.choice(rain_starts))
        else:
            s = int(rng.choice(cand))
        e = s + L
        if s < min_history or e > n or not candidate[s:e].all() or ok_hist[s - 1] < min_history:
            continue
        if busy[s - min_history:e].any():
            continue
        busy[s - min_history:e] = True
        out.append((s, L, kind))
        covered += float(eligible[s:e].sum())
    return sorted(out)


def inject(y5: np.ndarray, y10: np.ndarray, windows, rng: np.random.Generator, magnitude=None):
    """Returns (y5_obs, y10_obs, label, records). label = 1 + TYPES.index(type) on altered SM5 hours."""
    o5, o10 = np.asarray(y5, float).copy(), np.asarray(y10, float).copy()
    lab = np.zeros(len(o5), int)
    recs = []
    for s, L, kind in windows:
        base = str(rng.choice(BASE_FOR_COMPOUND)) if kind in ("rain_coincident", "correlated") else kind
        sub = np.random.default_rng(rng.integers(2**32))
        new5 = apply(o5, s, L, base, sub, magnitude)
        if kind == "correlated":
            o10 = _same(o10, o5, new5, s, L, base)
        seg = slice(s, s + L)
        altered = ~np.isclose(new5[seg], o5[seg], atol=1e-6, equal_nan=True) | (np.isnan(new5[seg]) & ~np.isnan(o5[seg]))
        lab[s:s + L][altered] = 1 + TYPES.index(kind)
        o5 = new5
        recs.append({"start": s, "length": L, "type": kind, "base": base, "altered_h": int(altered.sum())})
    return o5, o10, lab, recs


def _same(o10, o5, new5, s, L, base):
    """Apply to SM10 the same fault as was applied to SM5: additive types reuse the SM5 change,
    gain reuses the SM5 ratio."""
    out = o10.copy()
    seg = slice(s, s + L)
    if base == "gain":
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.where(o5[seg] > 1e-6, new5[seg] / o5[seg], 1.0)
        out[seg] = o10[seg] * g
    else:
        out[seg] = o10[seg] + (new5[seg] - o5[seg])
    return np.where(np.isnan(out), np.nan, np.clip(out, 0.0, 1.0))
