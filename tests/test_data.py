import numpy as np
import pandas as pd
import pytest

from data import clean, splits

CFG = clean.load_cfg()


def _row(**kw):
    base = dict(time=pd.Timestamp("2022-06-01 10:00"), SOIL_MOISTURE_5=0.2, SOIL_MOISTURE_10=0.25,
                SOIL_TEMP_5=20.0, SOIL_TEMP_10=19.0, P_CALC=0.0, T_HR_AVG=25.0, RH_HR_AVG=50.0,
                SOLARAD=300.0, SOLARAD_FLAG=0, RH_HR_AVG_FLAG=0)
    base.update(kw)
    return base


def _run(rows):
    df = pd.DataFrame(rows)
    out = clean.clean_frame(df, CFG).set_index("time")
    return clean.add_eligibility(out, CFG)


def test_sentinels_become_nan():
    out = _run([_row(SOIL_MOISTURE_5=-99.0, T_HR_AVG=-9999.0, SOLARAD=-99999.0)])
    assert out[["SOIL_MOISTURE_5", "T_HR_AVG", "SOLARAD"]].isna().all(axis=None)
    assert not out["elig_sm5"].iat[0]


def test_qc_flag_enforced():
    out = _run([_row(SOLARAD_FLAG=3), _row(RH_HR_AVG_FLAG=3)])
    assert np.isnan(out["SOLARAD"].iat[0]) and np.isnan(out["RH_HR_AVG"].iat[1])
    assert not out["eligible"].any()


@pytest.mark.parametrize("kw,ok5", [
    ({}, True),
    ({"SOIL_TEMP_5": 0.0}, False),          # frozen: strictly > 0 required
    ({"SOIL_MOISTURE_5": 1.2}, False),      # out of range
    ({"SOIL_MOISTURE_5": 0.0}, True),       # range is inclusive
    ({"P_CALC": np.nan}, False),            # predictor missing
])
def test_eligibility(kw, ok5):
    assert _run([_row(**kw)])["elig_sm5"].iat[0] == ok5


def test_parse_end_of_hour_to_hour_beginning(tmp_path):
    vals = ["94996", "20190101", "0100", "20181231", "1900", "2.622", "-96.85", "40.70"] + ["0.0"] * 30
    vals[19] = "C"
    p = tmp_path / "CRNH0203-2019-NE_Test.txt"
    line2 = vals.copy(); line2[3], line2[4] = "20190101", "0000"
    p.write_text(" ".join(vals) + "\n" + " ".join(line2) + "\n")
    df = clean.parse_file(p)
    assert df["time"].iat[0] == pd.Timestamp("2018-12-31 18:00")
    assert df["time"].iat[1] == pd.Timestamp("2018-12-31 23:00")   # 0000 = last hour of prev day


def test_splits_are_chronological_and_disjoint():
    idx = pd.date_range("2019-01-01", "2024-12-31 23:00", freq="h")
    s = splits.assign_split(idx)
    order = {"train": 0, "tune": 1, "calibrate": 2, "test": 3}
    codes = s.map(order).dropna().to_numpy()
    assert (np.diff(codes) >= 0).all()
    assert s[s == "train"].index.max() < s[s == "tune"].index.min()
    assert (s == "test").sum() == 24 * (pd.Timestamp("2025-01-01") - pd.Timestamp("2023-07-01")).days


def test_nine_windows_and_warmup():
    idx = pd.date_range("2023-07-01", "2024-12-31 23:00", freq="h")
    w = splits.window_id(idx)
    assert sorted(w.unique()) == list(range(1, 10))
    sc = splits.scored_mask(idx)
    for k in range(1, 10):
        hrs = w[w == k].index
        assert not sc[hrs[:24]].any() and sc[hrs[24:]].all()


@pytest.mark.parametrize("sand,clay,cls", [
    (92, 3, "sand"), (80, 5, "loamy sand"), (65, 10, "sandy loam"), (40, 20, "loam"),
    (20, 15, "silt loam"), (23, 35, "clay loam"), (10, 33, "silty clay loam"), (20, 55, "clay"),
])
def test_usda_texture(sand, clay, cls):
    from data.soil import usda_texture
    assert usda_texture(sand, clay) == cls
