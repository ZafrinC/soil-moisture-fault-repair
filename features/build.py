"""Causal features for the 5 cm reconstructors.

At target hour t, a feature uses only values at t or earlier. The current 5 cm
reading is never used: the 5 cm information comes only from the *anchor*, the last
trusted SM5 value at hour a < t (trusted = eligible, not alarmed/masked).

Two layers:
  station_frame(df, sm5_trusted)  per-hour features that do not depend on the anchor
                                  (computed once per station and trust mask)
  assemble(F, sm5_trusted, t_pos, a_pos)  adds the anchor features for target rows
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAIN_WINDOWS = (1, 3, 6, 24, 72)
SM10_LAGS = (1, 3, 6, 24)
NORM_WINDOW = 720        # 30 days, trailing
NORM_MIN = 72

STATION_COLS = (["sm10"] + [f"sm10_lag{k}" for k in SM10_LAGS] + ["dsm10_1h", "dsm10_3h"]
                + [f"rain_{k}h" for k in RAIN_WINDOWS]
                + ["t_air", "rh", "solar", "st5", "st10", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
                   "sm10_norm"])
ANCHOR_COLS = ["sm5_last", "hours_since", "sm5_last_norm", "dsm10_since_anchor"]
LGBM_FEATURES = STATION_COLS + ANCHOR_COLS

# rf_nolag (conventional baseline): weather + soil temperature only, no moisture at all
RF_NOLAG_FEATURES = ["t_air", "rh", "solar", "rain_1h", "rain_24h", "rain_72h", "st5", "st10",
                     "hour_sin", "hour_cos", "doy_sin", "doy_cos"]


def _robust_stats(x: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Trailing (causal, window ending at t inclusive) median and IQR."""
    r = x.rolling(NORM_WINDOW, min_periods=NORM_MIN)
    med = r.median()
    iqr = r.quantile(0.75) - r.quantile(0.25)
    return med, iqr.where(iqr > 1e-3, 1e-3)


def station_frame(df: pd.DataFrame, sm10_trusted: pd.Series | None = None) -> pd.DataFrame:
    """df: one station's processed parquet (full hourly grid, LST hour-beginning index)."""
    sm10 = df["SOIL_MOISTURE_10"].where(df["elig_sm10"]) if sm10_trusted is None else sm10_trusted
    F = pd.DataFrame(index=df.index)
    F["sm10"] = sm10
    for k in SM10_LAGS:
        F[f"sm10_lag{k}"] = sm10.shift(k)
    F["dsm10_1h"] = sm10 - sm10.shift(1)
    F["dsm10_3h"] = sm10 - sm10.shift(3)
    p = df["P_CALC"]
    for k in RAIN_WINDOWS:
        F[f"rain_{k}h"] = p.rolling(k, min_periods=1).sum()
    F["t_air"] = df["T_HR_AVG"]
    F["rh"] = df["RH_HR_AVG"]
    F["solar"] = df["SOLARAD"]
    F["st5"] = df["SOIL_TEMP_5"]
    F["st10"] = df["SOIL_TEMP_10"]
    h = df.index.hour.to_numpy()
    d = df.index.dayofyear.to_numpy()
    F["hour_sin"], F["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    F["doy_sin"], F["doy_cos"] = np.sin(2 * np.pi * d / 365.25), np.cos(2 * np.pi * d / 365.25)
    med10, iqr10 = _robust_stats(sm10)
    F["sm10_norm"] = (sm10 - med10) / iqr10
    return F.astype("float32")


def sm5_norm_stats(sm5_trusted: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    med, iqr = _robust_stats(sm5_trusted)
    return med.to_numpy(), iqr.to_numpy()


def assemble(F: pd.DataFrame, sm5_trusted: np.ndarray, t_pos: np.ndarray, a_pos: np.ndarray,
             med5: np.ndarray, iqr5: np.ndarray) -> pd.DataFrame:
    """Feature rows for targets at positions t_pos with anchors a_pos (a < t, trusted)."""
    assert (a_pos < t_pos).all()
    X = F.iloc[t_pos].reset_index(drop=True).copy()
    y_a = sm5_trusted[a_pos]
    X["sm5_last"] = y_a
    X["hours_since"] = (t_pos - a_pos).astype("float32")
    X["sm5_last_norm"] = (y_a - med5[a_pos]) / iqr5[a_pos]
    X["dsm10_since_anchor"] = F["sm10"].to_numpy()[t_pos] - F["sm10"].to_numpy()[a_pos]
    return X[LGBM_FEATURES].astype("float32")


def last_trusted_before(trusted: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """For each position p, the largest a < p with trusted[a]; -1 if none."""
    idx = np.where(trusted, np.arange(len(trusted)), -1)
    run = np.maximum.accumulate(idx)
    prev = np.concatenate([[-1], run[:-1]])
    return prev[pos]
