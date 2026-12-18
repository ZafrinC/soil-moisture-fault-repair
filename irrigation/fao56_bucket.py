"""FAO-56 single-layer bucket scheduler driven by the SM5 series and observed rain (E9).

Daily decision at 06:00 LST:
  Dr   = 1000 * Zr * (FC - theta), theta = last finite SM5 value in 00:00-06:00 (NaN -> no
         sensor information; the bucket carries its own state forward with the water balance)
  need = Dr + ETc(day) - P(day)      (observed rain of the coming 24 h used as a perfect forecast)
  irrigate `need` mm if need > RAW = p * TAW, TAW = 1000 * Zr * (FC - WP)
ETc = Kc * ET0, ET0 by Hargreaves (FAO-56 Eq. 52) from daily Tmax/Tmin of hourly air temperature
and extraterrestrial radiation (Eq. 21) at the station latitude.
FC/WP from FAO-56 Table 19 (mid-range values) for the station's SSURGO texture.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ZR, P_DEPL, KC = 0.30, 0.50, 1.0
FC_WP = {  # texture: (theta_FC, theta_WP), m3/m3, FAO-56 Table 19 mid-range
    "sand": (0.12, 0.045), "loamy sand": (0.14, 0.06), "sandy loam": (0.23, 0.10), "loam": (0.25, 0.12),
    "silt loam": (0.29, 0.15), "silt": (0.32, 0.15), "silty clay loam": (0.34, 0.21),
    "silty clay": (0.36, 0.23), "clay": (0.36, 0.24), "clay loam": (0.32, 0.20),
    "sandy clay loam": (0.27, 0.17), "sandy clay": (0.33, 0.22),
}
DEFAULT = "loam"


def ra_mj(doy: np.ndarray, lat_deg: float) -> np.ndarray:
    phi = np.deg2rad(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    return 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))


def et0_hargreaves(t_air: pd.Series, lat: float) -> pd.Series:
    d = t_air.resample("D").agg(["max", "min", "mean"])
    ra = ra_mj(d.index.dayofyear.to_numpy(), lat)
    et0 = 0.0023 * (d["mean"] + 17.8) * np.sqrt(np.clip(d["max"] - d["min"], 0, None)) * ra * 0.408
    return et0.clip(lower=0).fillna(0.0)


def schedule(sm5: pd.Series, rain: pd.Series, t_air: pd.Series, lat: float, texture: str) -> pd.DataFrame:
    fc, wp = FC_WP.get(str(texture).lower(), FC_WP[DEFAULT])
    taw = 1000 * ZR * (fc - wp)
    raw = P_DEPL * taw
    et0 = et0_hargreaves(t_air, lat)
    p_day = rain.fillna(0).resample("D").sum()
    morning = sm5.between_time("00:00", "06:00").resample("D").last()
    dr_model = 0.0
    rows = []
    for day in et0.index:
        th = morning.get(day, np.nan)
        dr = np.clip(1000 * ZR * (fc - th), 0, taw) if np.isfinite(th) else dr_model
        need = dr + KC * et0[day] - p_day.get(day, 0.0)
        irr = need > raw
        amt = float(need) if irr else 0.0
        dr_model = float(np.clip(dr + KC * et0[day] - p_day.get(day, 0.0) - amt, 0, taw))
        rows.append({"day": day, "dr": dr, "need": need, "irrigate": bool(irr), "amount_mm": amt,
                     "sensor_used": bool(np.isfinite(th))})
    return pd.DataFrame(rows).set_index("day")
