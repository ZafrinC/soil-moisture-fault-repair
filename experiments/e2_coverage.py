"""E2: split and coverage checks for the 25 approved stations.

Usage: python -m experiments.e2_coverage

Outputs (results/e2/<ts>/):
  split_hours.csv    eligible hours per station x split (train/tune/calibrate/test)
  window_hours.csv   scored eligible hours per station x test window (warm-up excluded)
  long_gaps.csv      every run of >= 7 consecutive days without an eligible hour,
                     with how much of it is frozen (soil temp <= 0 C at 5 or 10 cm)
  checks.csv         pass/fail of the data checks below
Checks:
  * every station: test-period missing <= 30% (station replacement rule)
  * splits are chronological, disjoint, and identical across stations
  * development stations have eligible hours in train, tune and calibrate
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from data import splits
from experiments.common import ROOT, Run

CFG = yaml.safe_load((ROOT / "config/base.yaml").read_text())
PROC = ROOT / CFG["data"]["processed_dir"]
GAP_DAYS = 7


def gaps(df: pd.DataFrame, wban: str, station: str) -> list[dict]:
    elig = df["eligible"].to_numpy()
    frozen = ((df["SOIL_TEMP_5"] <= 0) | (df["SOIL_TEMP_10"] <= 0)).to_numpy()
    out, i, n = [], 0, len(elig)
    while i < n:
        if elig[i]:
            i += 1
            continue
        j = i
        while j < n and not elig[j]:
            j += 1
        if j - i >= GAP_DAYS * 24:
            sp = splits.assign_split(df.index[i:j])
            out.append({"wban": wban, "station": station, "start": df.index[i], "end": df.index[j - 1],
                        "days": round((j - i) / 24, 1), "frozen_share": round(float(frozen[i:j].mean()), 3),
                        "splits": ",".join(sorted(set(sp) - {""}))})
        i = j
    return out


def main() -> None:
    with Run("e2", "python -m experiments.e2_coverage") as run:
        st = pd.read_csv(ROOT / "results/e1/latest/stations.csv", dtype={"wban": str})
        approved = CFG["stations"]["approved"]
        assert set(st["wban"]) == set(approved), "results/e1/latest is not the approved station set"
        rows, wrows, grows, checks = [], [], [], []
        split_ref = None
        for r in st.itertuples():
            df = pd.read_parquet(PROC / f"{r.wban}.parquet")
            sp = splits.assign_split(df.index)
            wid = splits.window_id(df.index)
            sc = splits.scored_mask(df.index)
            if split_ref is None:
                split_ref = sp.to_numpy()
            same = bool((sp.to_numpy() == split_ref).all())
            row = {"wban": r.wban, "station": r.station, "state": r.state, "role": r.role}
            for name in ("train", "tune", "calibrate", "test"):
                m = (sp == name).to_numpy()
                row[f"{name}_hours"] = int(m.sum())
                row[f"{name}_eligible_hours"] = int(df["eligible"].to_numpy()[m].sum())
                row[f"{name}_eligible_frac"] = round(row[f"{name}_eligible_hours"] / max(m.sum(), 1), 4)
            rows.append(row)
            w = {"wban": r.wban, "station": r.station, "role": r.role}
            for k in range(1, 10):
                m = ((wid == k) & sc).to_numpy()
                w[f"w{k}"] = int(df["eligible"].to_numpy()[m].sum())
            w["windows_ge_50pct"] = int(sum(
                w[f"w{k}"] >= 0.5 * ((wid == k) & sc).sum() for k in range(1, 10)))
            wrows.append(w)
            grows += gaps(df, r.wban, r.station)
            checks.append({"wban": r.wban, "check": "same split calendar as first station", "pass": same})
            checks.append({"wban": r.wban, "check": "test missing <= 0.30",
                           "pass": bool(r.test_missing <= CFG["eligibility"]["max_test_missing"])})
            if r.role == "dev":
                for name in ("train", "tune", "calibrate"):
                    checks.append({"wban": r.wban, "check": f"dev station has eligible {name} hours",
                                   "pass": row[f"{name}_eligible_hours"] > 0})
        idx = pd.date_range(CFG["data"]["study_start"], CFG["data"]["study_end"], freq="h")
        sp = splits.assign_split(idx)
        order = {"train": 0, "tune": 1, "calibrate": 2, "test": 3}
        codes = sp.map(order).dropna().to_numpy()
        checks.append({"wban": "all", "check": "splits chronological and disjoint", "pass": bool((np.diff(codes) >= 0).all())})
        pd.DataFrame(rows).to_csv(run.dir / "split_hours.csv", index=False)
        pd.DataFrame(wrows).to_csv(run.dir / "window_hours.csv", index=False)
        pd.DataFrame(grows).to_csv(run.dir / "long_gaps.csv", index=False)
        ch = pd.DataFrame(checks)
        ch.to_csv(run.dir / "checks.csv", index=False)
        nfail = int((~ch["pass"]).sum())
        run.note = f"{len(ch)} checks, {nfail} failed; {len(grows)} gaps >= {GAP_DAYS} d"
        print(run.note)
        if nfail:
            print(ch[~ch["pass"]].to_string())


if __name__ == "__main__":
    main()
