"""Severity grid: duration x magnitude, 4 levels per fault type.

Pure data: this module applies nothing, so it is safe to use from tuning code. A fault family's
apply(..., magnitude=m) takes one of these magnitudes in place of a random draw.
Magnitudes are the parameter each family draws at random (units in comments).
"""
from __future__ import annotations

DURATIONS = [3, 6, 12, 24, 48]

LEVELS = {
    # test family
    "exp_drift": [0.01, 0.03, 0.05, 0.08],      # total change at window end, m3/m3
    "offset": [0.02, 0.04, 0.06, 0.08],         # step bias, m3/m3
    "gain": [0.9, 0.8, 0.75, 0.7],              # multiplicative gain (1/g also used with sign +)
    "saturation": [0.8, 0.7, 0.6, 0.5],         # clip percentile of trailing 30-day values
    "dropout": [0.3, 0.4, 0.5, 0.6],            # missing fraction
    # tuning family
    "drift": [0.005, 0.02, 0.04, 0.06],
    "noise": [0.01, 0.015, 0.02, 0.03],
    "spike": [0.05, 0.065, 0.08, 0.10],
}


def grid(kinds):
    return [(k, d, lvl, m) for k in kinds if k in LEVELS for d in DURATIONS
            for lvl, m in enumerate(LEVELS[k], 1)]
