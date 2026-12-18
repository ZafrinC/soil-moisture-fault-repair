"""Irrigation modules on development TUNE data only (2022, development station)."""
import numpy as np
import pandas as pd
import pytest

from experiments.common import ROOT
from irrigation import fao56_bucket as B
from irrigation import metrics as M
from irrigation import trigger as T

DEV = ROOT / "data/processed/53182.parquet"      # Goodwell OK, development station


@pytest.fixture(scope="module")
def tune():
    if not DEV.exists():
        pytest.skip("processed data not available")
    df = pd.read_parquet(DEV)
    return df[(df.index >= "2022-01-01") & (df.index < "2023-01-01")]


def test_threshold_uses_first_30_days_only():
    idx = pd.date_range("2023-01-01", periods=24 * 60, freq="h")
    s = pd.Series(np.r_[np.full(24 * 30, 0.2), np.full(24 * 30, 0.4)], index=idx)
    assert T.threshold(s) == pytest.approx(0.2)


def test_events_refractory():
    y = np.r_[np.full(10, 0.3), np.full(60, 0.1)]
    e = T.events(y, 0.2)
    assert list(e) == [10, 34, 58]


def test_trigger_truth_vs_truth_is_perfect(tune):
    y = tune["SOIL_MOISTURE_5"].where(tune.elig_sm5).to_numpy(float)
    thr = np.nanpercentile(y[:720], 30)
    sc = np.ones(len(y), bool)
    m = M.trigger_metrics(y, y, thr, tune.index, sc)
    assert m["false_events"] == 0 and m["missed_events"] == 0 and m["decision_accuracy"] == 1.0
    m2 = M.trigger_metrics(y, y - 0.05, thr, tune.index, sc)      # dry-biased sensor
    assert m2["false_events"] > 0 and m2["events_policy"] >= m["events_policy"]
    m3 = M.trigger_metrics(y, np.full(len(y), np.nan), thr, tune.index, sc)
    assert m3["events_policy"] == 0 and m3["stress_hours"] >= m["stress_hours"]


def test_bucket_on_dev_tune(tune):
    y = tune["SOIL_MOISTURE_5"].where(tune.elig_sm5)
    s_t = B.schedule(y, tune.P_CALC, tune.T_HR_AVG, 36.6, "silt loam")
    et0 = B.et0_hargreaves(tune.T_HR_AVG, 36.6)
    assert 1.0 < et0[et0.index.month.isin([6, 7])].mean() < 12.0 and et0[et0.index.month == 1].mean() < et0.mean()
    assert s_t.irrigate.any()
    assert M.bucket_metrics(s_t, s_t)["decision_accuracy"] == 1.0
    s_w = B.schedule(y + 0.05, tune.P_CALC, tune.T_HR_AVG, 36.6, "silt loam")     # wet-biased sensor
    bm = M.bucket_metrics(s_t, s_w)
    assert bm["missed_irrigation_days"] > 0 and bm["water_under_mm"] > 0


def test_unresolved_fallback_last_trusted():
    from irrigation.fallback import fill_unresolved
    from policy.gate import ABSTAIN, KEEP, REPAIR
    obs = np.array([0.20, 0.21, 0.90, np.nan, 0.22, 0.50, 0.51])
    st = np.array([ABSTAIN, KEEP, ABSTAIN, ABSTAIN, KEEP, REPAIR, ABSTAIN])
    y = np.array([np.nan, 0.21, np.nan, np.nan, 0.22, 0.23, np.nan])
    out = fill_unresolved(y, st, obs)
    assert np.isnan(out[0])                      # no trusted history yet
    assert out[2] == 0.21 and out[3] == 0.21     # alarmed readings are not trusted
    assert out[5] == 0.23                        # repaired value kept as is
    assert out[6] == 0.22                        # repair (or its raw reading) is not a fallback source
    keep = np.zeros(4, int)
    o2 = np.array([0.1, np.nan, 0.2, 0.3])
    assert np.array_equal(fill_unresolved(o2, keep, o2), o2, equal_nan=True)   # 'none' unchanged
