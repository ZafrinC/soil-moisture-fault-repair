"""B10 step 1: the fresh held-out station set (stations that PASSED the E1 eligibility rule but were not
among the 25 selected). Data only: no model is run and no result is looked at.

Usage: python -m experiments.b10_fresh

Output (results/b10/<ts>/ + latest):
  fresh_stations.csv  wban, name, state, lat, lon, region, texture, E1 eligibility metrics, scored eligible
                      hours per test window (w1..w9, warm-up excluded, as in E2), distance to the nearest
                      selected station (and its role) and to the nearest development station, and the
                      label-free artifact screen used for Kingston in E3c (rate of unexplained 1-h SM5 steps).
The stations were downloaded and cleaned by the same data/download_uscrn.py + data/clean.py run as the 25
(E1 screened all 133 candidates); this script checks that each processed file exists.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import yaml

from data import splits
from experiments.common import ROOT, Run

CFG = yaml.safe_load((ROOT / "config/base.yaml").read_text())
PROC = ROOT / CFG["data"]["processed_dir"]


def km(a, b, c, d):
    a, b, c, d = map(math.radians, (a, b, c, d))
    return 2 * 6371 * math.asin(math.sqrt(math.sin((c - a) / 2) ** 2 +
                                          math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2))


def main() -> None:
    with Run("b10", "python -m experiments.b10_fresh") as run:
        cand = pd.read_csv(ROOT / "results/e1/latest/candidates.csv", dtype={"wban": str})
        sel = pd.read_csv(ROOT / "results/e1/latest/stations.csv", dtype={"wban": str})
        fresh = cand[cand["pass"].astype(bool) & ~cand["wban"].isin(sel["wban"])].copy()
        rows = []
        for r in fresh.itertuples():
            f = PROC / f"{r.wban}.parquet"
            assert f.exists(), f"missing processed file {f}"
            df = pd.read_parquet(f)
            wid, sc = splits.window_id(df.index), splits.scored_mask(df.index)
            el = df["eligible"].to_numpy()
            row = {"wban": r.wban, "station": r.station, "state": r.state, "lat": r.lat, "lon": r.lon,
                   "region": r.region, "role": "fresh", "texture": r.texture,
                   "eligible_fraction": r.eligible_fraction, "eligible_nonfrozen": r.eligible_nonfrozen,
                   "worst_season_set": r.worst_season_set, "test_missing": r.test_missing}
            for k in range(1, 10):
                row[f"w{k}"] = int(el[((wid == k) & sc).to_numpy()].sum())
            row["windows_ge_50pct"] = int(sum(row[f"w{k}"] >= 0.5 * ((wid == k) & sc).sum() for k in range(1, 10)))
            d = sorted((km(r.lat, r.lon, s.lat, s.lon), s.station, s.role) for s in sel.itertuples())
            row["nearest_selected_km"] = round(d[0][0], 1)
            row["nearest_selected"] = d[0][1]
            row["nearest_selected_role"] = d[0][2]
            row["nearest_dev_km"] = round(min(x[0] for x in d if x[2] == "dev"), 1)
            # label-free artifact screen (E3c definition): |dSM5| > 0.02 in 1 h with < 0.2 mm rain in 6 h,
            # over scored test hours
            y = df["SOIL_MOISTURE_5"].where(df["eligible"])
            dy = y.diff().abs()
            rain6 = df["P_CALC"].fillna(0).rolling(6, min_periods=1).sum()
            m = sc.to_numpy() & dy.notna().to_numpy()
            row["unexplained_step_rate"] = float(((dy > 0.02) & (rain6 < 0.2)).to_numpy()[m].mean())
            rows.append(row)
        out = pd.DataFrame(rows).sort_values(["region", "wban"])
        for c in ("eligible_fraction", "eligible_nonfrozen", "worst_season_set", "test_missing", "unexplained_step_rate"):
            out[c] = out[c].map(lambda v: float(f"{v:.4g}"))
        out.to_csv(run.dir / "fresh_stations.csv", index=False)
        run.note = (f"{len(out)} fresh stations; regions {out.region.value_counts().to_dict()}; "
                    f"{(out.nearest_dev_km < 100).sum()} within 100 km of a dev station")
        print(run.note)


if __name__ == "__main__":
    main()
