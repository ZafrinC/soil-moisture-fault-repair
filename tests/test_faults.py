import numpy as np
import pandas as pd
import pytest

from faults import input_faults as IF
from faults import severity
from faults import test_family as TF


def series(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y5 = np.clip(0.25 + 0.05 * np.sin(np.arange(n) / 50) + rng.normal(0, 0.002, n), 0, 1)
    y10 = y5 + 0.02
    rain = np.where(rng.random(n) < 0.03, rng.uniform(0.5, 5, n), 0.0)
    return y5, y10, rain


@pytest.mark.parametrize("kind", ["exp_drift", "offset", "gain", "saturation", "dropout"])
def test_apply_alters_only_window(kind):
    y5, _, _ = series()
    if kind == "saturation":      # needs values above the trailing percentile inside the window
        y5 = np.linspace(0.1, 0.4, len(y5))
    out = TF.apply(y5, 500, 24, kind, np.random.default_rng(1))
    assert np.array_equal(out[:500], y5[:500]) and np.array_equal(out[524:], y5[524:])
    assert not np.allclose(out[500:524], y5[500:524], equal_nan=False)


def test_offset_persists_and_dropout_fraction():
    y5, _, _ = series()
    out = TF.apply(y5, 100, 48, "offset", np.random.default_rng(2), magnitude=0.05)
    assert np.allclose(np.abs(out[100:148] - y5[100:148]), 0.05, atol=1e-9)
    d = TF.apply(y5, 100, 24, "dropout", np.random.default_rng(3), magnitude=0.5)
    assert np.isnan(d[100:124]).sum() == 12


def test_exp_drift_grows():
    y5, _, _ = series()
    out = TF.apply(y5, 100, 24, "exp_drift", np.random.default_rng(4), magnitude=0.08)
    dev = np.abs(out[100:124] - y5[100:124])
    assert np.all(np.diff(dev) > -1e-12) and abs(dev[-1] - 0.08) < 1e-9


def test_saturation_is_causal_percentile():
    y5, _, _ = series()
    s = 1000
    out = TF.apply(y5, s, 24, "saturation", np.random.default_rng(5), magnitude=0.6)
    cap = np.quantile(y5[s - 720:s], 0.6)
    assert np.all(out[s:s + 24] <= cap + 1e-12)


def test_placement_rules_and_rain_coincidence():
    y5, y10, rain = series(6000)
    elig = np.ones(6000, bool)
    cand = np.zeros(6000, bool)
    cand[100:] = True
    w = TF.place(elig, cand, rain, np.random.default_rng(7))
    busy = np.zeros(6000, bool)
    for s, L, kind in w:
        assert s >= 24 and not busy[s - 24:s + L].any() and cand[s:s + L].all()
        busy[s - 24:s + L] = True
        if kind == "rain_coincident":
            assert (rain[max(0, s - 3):s + 1] >= TF.RAIN_MM).any()
        if kind == "dropout":
            assert L == 24
    cov = sum(L for s, L, _ in w) / cand.sum()
    assert 0.09 <= cov <= 0.13


def test_inject_labels_and_correlated():
    y5, y10, rain = series(6000)
    w = [(200, 24, "correlated"), (400, 12, "offset"), (800, 24, "dropout")]
    o5, o10, lab, recs = TF.inject(y5, y10, w, np.random.default_rng(8))
    assert (lab[200:224] == 1 + TF.TYPES.index("correlated")).all()
    assert np.allclose(o10[200:224] - y10[200:224], o5[200:224] - y5[200:224], atol=1e-9) or recs[0]["base"] == "gain"
    assert np.array_equal(o10[400:412], y10[400:412])
    assert (lab[800:824] > 0).sum() == np.isnan(o5[800:824]).sum()
    assert (lab[:200] == 0).all()


def test_input_faults():
    n = 500
    df = pd.DataFrame({"SOIL_MOISTURE_10": np.full(n, 0.3, "float32"), "P_CALC": np.ones(n, "float32"),
                       "T_HR_AVG": np.full(n, 20.0, "float32")})
    rng = np.random.default_rng(9)
    out = IF.apply(df, 100, 48, "rain_zero", rng)
    assert (out.P_CALC.iloc[100:148] == 0).all() and (out.P_CALC.iloc[:100] == 1).all()
    out = IF.apply(df, 100, 48, "tair_bias", rng)
    assert 2 <= abs(out.T_HR_AVG.iloc[120] - 20) <= 5 and (df.T_HR_AVG == 20).all()
    out, lab, recs = IF.inject(df, [(10, 24), (200, 48)], rng)
    assert (lab[10:34] > 0).all() and lab[0] == 0 and len(recs) == 2


def test_severity_grid():
    g = severity.grid(["offset", "gain"])
    assert len(g) == 2 * 5 * 4


def test_stuck_variants():
    y5, _, _ = series()
    rng = np.random.default_rng(10)
    for kind, L in (("stuck_last_24", 24), ("stuck_last_48", 48)):
        out = TF.apply(y5, 300, L, kind, rng)
        assert np.all(out[300:300 + L] == y5[299]) and np.array_equal(out[300 + L:], y5[300 + L:])
    out = TF.apply(y5, 300, 24, "stuck_jitter", rng)
    d = out[300:324] - y5[299]
    assert np.all(np.isclose(np.abs(d), 0) | np.isclose(np.abs(d), TF.RESOLUTION)) and np.ptp(out[300:324]) > 0
    out = TF.apply(y5, 300, 24, "stuck_constant", rng, magnitude=0.42)
    assert np.all(out[300:324] == 0.42)


def test_stuck_placement_lengths():
    y5, y10, rain = series(20000)
    elig, cand = np.ones(20000, bool), np.ones(20000, bool)
    w = TF.place(elig, cand, rain, np.random.default_rng(11),
                 types=("stuck_last_24", "stuck_last_48", "stuck_jitter", "stuck_constant"))
    for s, L, k in w:
        assert L == TF.FIXED_LEN.get(k, L) and (k not in TF.FIXED_LEN or L == TF.FIXED_LEN[k])
    assert {k for _, _, k in w} == {"stuck_last_24", "stuck_last_48", "stuck_jitter", "stuck_constant"}
