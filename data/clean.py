"""Parse USCRN hourly02 files into one hourly parquet per station.

Usage: python -m data.clean

Output: data/processed/<WBAN>.parquet, indexed by `time` = LST hour-beginning
(USCRN stamps the END of the hour; LST has no daylight saving, so the index is
unique and monotonic). The full hourly grid 2019-01-01 00:00 .. 2024-12-31 23:00
is kept; missing hours are NaN rows, never dropped.

Cleaning:
  * sentinels (-99999, -9999, -99, -99.000; anything <= -99) -> NaN
  * SOLARAD / RH_HR_AVG set to NaN when their QC flag != 0 (README Note G: 3 = erroneous)
Eligibility columns (bool):
  * elig_sm5 : SM5 in [0,1], SOIL_TEMP_5 > 0 C, all met predictors finite
  * elig_sm10: SM10 in [0,1], SOIL_TEMP_10 > 0 C, all met predictors finite
  * eligible : elig_sm5 & elig_sm10
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

HEADERS = ("WBANNO UTC_DATE UTC_TIME LST_DATE LST_TIME CRX_VN LONGITUDE LATITUDE T_CALC "
           "T_HR_AVG T_MAX T_MIN P_CALC SOLARAD SOLARAD_FLAG SOLARAD_MAX SOLARAD_MAX_FLAG "
           "SOLARAD_MIN SOLARAD_MIN_FLAG SUR_TEMP_TYPE SUR_TEMP SUR_TEMP_FLAG SUR_TEMP_MAX "
           "SUR_TEMP_MAX_FLAG SUR_TEMP_MIN SUR_TEMP_MIN_FLAG RH_HR_AVG RH_HR_AVG_FLAG "
           "SOIL_MOISTURE_5 SOIL_MOISTURE_10 SOIL_MOISTURE_20 SOIL_MOISTURE_50 "
           "SOIL_MOISTURE_100 SOIL_TEMP_5 SOIL_TEMP_10 SOIL_TEMP_20 SOIL_TEMP_50 "
           "SOIL_TEMP_100").split()

FNAME_RE = re.compile(r"CRNH0203-(\d{4})-([A-Z]{2})_(.+)\.txt$")


def load_cfg() -> dict:
    return yaml.safe_load((ROOT / "config/base.yaml").read_text())


def parse_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=HEADERS,
                     dtype={"WBANNO": str, "CRX_VN": str, "SUR_TEMP_TYPE": str,
                            "LST_DATE": str, "LST_TIME": str})
    end = (pd.to_datetime(df["LST_DATE"], format="%Y%m%d")
           + pd.to_timedelta(df["LST_TIME"].astype(int) // 100, unit="h"))
    df["time"] = end - pd.Timedelta(hours=1)
    return df


def clean_frame(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    d, e = cfg["data"], cfg["eligibility"]
    out = df[["time"] + d["columns"]].copy()
    for c in d["columns"]:
        v = pd.to_numeric(out[c], errors="coerce").astype("float64")
        a = v.to_numpy()
        v[np.isin(a, d["sentinels"]) | (a <= d["sentinel_floor"])] = np.nan
        out[c] = v
    for col, flag in d["qc_flag_columns"].items():
        bad = pd.to_numeric(df[flag], errors="coerce").fillna(0).to_numpy() != 0
        out.loc[bad, col] = np.nan
    return out


def add_eligibility(out: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    e, d = cfg["eligibility"], cfg["data"]
    lo, hi = e["sm_range"]
    tmin = e["min_soil_temp_c"]
    met_ok = np.isfinite(out[d["met_predictors"]]).all(axis=1)

    def ok(sm: str, st: str) -> pd.Series:
        v = out[sm]
        return v.notna() & (v >= lo) & (v <= hi) & (out[st] > tmin) & met_ok

    out["elig_sm5"] = ok("SOIL_MOISTURE_5", "SOIL_TEMP_5")
    out["elig_sm10"] = ok("SOIL_MOISTURE_10", "SOIL_TEMP_10")
    out["eligible"] = out["elig_sm5"] & out["elig_sm10"]
    out["frozen5"] = out["SOIL_TEMP_5"] <= tmin
    return out


def build_station(args: tuple[str, list[Path], dict]) -> tuple[str, dict]:
    key, files, cfg = args
    d = cfg["data"]
    frames = [parse_file(p) for p in sorted(files)]
    raw = pd.concat(frames, ignore_index=True)
    wban = raw["WBANNO"].mode().iat[0]
    lat, lon = float(raw["LATITUDE"].median()), float(raw["LONGITUDE"].median())
    cl = clean_frame(raw, cfg).drop_duplicates("time", keep="first").set_index("time").sort_index()
    grid = pd.date_range(d["study_start"], d["study_end"], freq="h", name="time")
    cl = cl.reindex(grid)
    cl = add_eligibility(cl, cfg)
    for c in d["columns"]:
        cl[c] = cl[c].astype("float32")
    dest = ROOT / d["processed_dir"] / f"{wban}.parquet"
    cl.to_parquet(dest)
    state, name = key.split("|")
    return wban, {"wban": wban, "file_key": name, "state": state, "lat": lat, "lon": lon,
                  "n_hours": len(cl), "eligible_frac": float(cl["eligible"].mean())}


def main() -> int:
    cfg = load_cfg()
    raw = ROOT / cfg["data"]["raw_dir"]
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in raw.glob("*/CRNH0203-*.txt"):
        m = FNAME_RE.search(p.name)
        if m:
            groups[f"{m.group(2)}|{m.group(3)}"].append(p)
    (ROOT / cfg["data"]["processed_dir"]).mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor() as ex:
        for wban, info in ex.map(build_station, [(k, v, cfg) for k, v in groups.items()]):
            rows.append(info)
            print(f"{wban} {info['state']} {info['file_key']:<28} elig={info['eligible_frac']:.3f}",
                  flush=True)
    idx = pd.DataFrame(rows).sort_values(["state", "file_key"])
    idx.to_csv(ROOT / cfg["data"]["processed_dir"] / "index.csv", index=False)
    print(f"{len(idx)} stations written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
