import numpy as np
import pandas as pd

from faults.placement import mask_from_windows, place_windows
from features.build import assemble, last_trusted_before, sm5_norm_stats, station_frame


def _toy(n=24 * 60, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="h")
    df = pd.DataFrame({
        "SOIL_MOISTURE_5": 0.2 + 0.01 * rng.standard_normal(n), "SOIL_MOISTURE_10": 0.25 + 0.01 * rng.standard_normal(n),
        "SOIL_TEMP_5": 10.0, "SOIL_TEMP_10": 10.0, "P_CALC": rng.exponential(0.1, n), "T_HR_AVG": 20.0,
        "RH_HR_AVG": 50.0, "SOLARAD": 100.0}, index=idx)
    df["elig_sm5"] = df["elig_sm10"] = df["eligible"] = True
    return df


def test_last_trusted_before():
    tr = np.array([1, 0, 0, 1, 0, 1], bool)
    assert last_trusted_before(tr, np.array([0, 1, 2, 3, 4, 5])).tolist() == [-1, 0, 0, 0, 3, 3]


def test_features_never_see_current_sm5():
    df = _toy()
    y = df["SOIL_MOISTURE_5"].to_numpy().copy()
    F = station_frame(df)
    t, a = np.array([500, 900]), np.array([480, 899])
    med, iqr = sm5_norm_stats(pd.Series(y, index=df.index))
    X1 = assemble(F, y, t, a, med, iqr)
    y2 = y.copy()
    y2[t] += 0.3                      # change the current readings (and everything after the anchor)
    y2[a.max() + 1:] += 0.1
    med2, iqr2 = sm5_norm_stats(pd.Series(y2, index=df.index))
    X2 = assemble(F, y2, t, a, med2, iqr2)
    pd.testing.assert_frame_equal(X1, X2)


def test_features_are_causal_in_covariates():
    df = _toy()
    F1 = station_frame(df)
    df2 = df.copy()
    df2.iloc[700:, :8] = df2.iloc[700:, :8] * 1.5     # perturb the future
    F2 = station_frame(df2)
    pd.testing.assert_frame_equal(F1.iloc[:700], F2.iloc[:700])


def test_placement_rules():
    n = 24 * 365
    rng = np.random.default_rng(11)
    elig = np.ones(n, bool)
    elig[rng.choice(n, 500, replace=False)] = False
    cand = np.zeros(n, bool)
    cand[24 * 30:] = True
    win = place_windows(elig, cand, [3, 6, 12, 24, 48], rng)
    m = mask_from_windows(n, win)
    assert abs(elig[m].sum() / (elig & cand).sum() - 0.10) < 0.02
    ends = 0
    for s, L in win:
        assert s >= ends + 24, "windows overlap or lack 24 h of unmasked history"
        assert elig[s - 24:s].all() and cand[s:s + L].all()
        ends = s + L
