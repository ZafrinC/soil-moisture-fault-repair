"""E1: screen USCRN stations and select 5 development + 20 held-out stations.

Usage: python -m experiments.e1_stations

Inputs : data/processed/<WBAN>.parquet (data/clean.py), data/raw/stations.tsv
Outputs: results/e1/<ts>/candidates.csv  every CONUS station with screening metrics
         results/e1/<ts>/stations.csv    the 25 selected stations
         results/e1/<ts>/monthly_coverage.csv
         figs/e1_station_map.{pdf,png}, figs/e1_coverage.{pdf,png}

Selection (deterministic, uses no model or held-out score):
  1. pass (config eligibility, revised 2026-12-16) =
       eligible / non-frozen hours >= 0.80 (2019-2024)
       AND eligible / all hours >= 0.50 (2019-2024)
       AND in every test season set, eligible / non-frozen hours >= 0.60
       AND test-period missing fraction <= 0.30
  2. per-region quotas (config stations.region_quota); if a region has too few
     passing stations, the spare slots go to the regions with the most spare candidates
  3. development station of each dev region = highest eligible fraction (all hours)
     over the development periods (train + tune + calibrate), unless pinned in config
  4. remaining slots filled greedily per region (stations with test missing
     <= prefer_test_missing first): the next station maximizes its
     minimum dissimilarity to stations already chosen (distance/500 km +
     |d sand|/20 % + |d clay|/20 %), subject to >= min_separation_km
"""
from __future__ import annotations

import io
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

from data import soil, splits
from experiments.common import ROOT, Run

CFG = yaml.safe_load((ROOT / "config/base.yaml").read_text())
PROC = ROOT / CFG["data"]["processed_dir"]
STATES_ZIP = ROOT / "data/cache/cb_2018_us_state_20m.zip"
STATES_URL = "https://www2.census.gov/geo/tiger/GENZ2018/shp/cb_2018_us_state_20m.zip"


# ---------------------------------------------------------------- screening
def region_of(wban: str, state: str, lon: float) -> str | None:
    sc = CFG["stations"]
    if wban in sc.get("region_overrides", {}):
        return sc["region_overrides"][wban]
    if state == "TX" and lon < sc["tx_southwest_lon"]:
        return "Southwest arid"
    for reg, states in sc["regions"].items():
        if state in states:
            return reg
    return None


# Regions: by state, TX west of 103 W -> Southwest arid, plus the WBAN overrides in
# config (stations.region_overrides) where the state label misstates the climate.


def season_sets() -> dict[str, list]:
    """Test windows grouped by calendar months, e.g. 'Jul-Aug' -> [2023 window, 2024 window]."""
    sets: dict[str, list] = {}
    for lo, hi in splits.test_windows():
        key = f"{lo:%b}-{(hi - pd.Timedelta(hours=1)):%b}"
        sets.setdefault(key, []).append((lo, hi))
    return sets


def station_metrics(path: Path) -> dict:
    df = pd.read_parquet(path)
    frozen = (df["SOIL_TEMP_5"] <= 0) | (df["SOIL_TEMP_10"] <= 0)
    nf = ~frozen
    sp = splits.assign_split(df.index)
    lo, hi = CFG["eligibility"]["sm_range"]
    met = np.isfinite(df[CFG["data"]["met_predictors"]]).all(axis=1)
    valid = (df["SOIL_MOISTURE_5"].between(lo, hi) & df["SOIL_MOISTURE_10"].between(lo, hi) & met)
    dev = sp.isin(["train", "tune", "calibrate"])
    test = sp == "test"
    per_set = {}
    for key, ws in season_sets().items():
        m = np.zeros(len(df), dtype=bool)
        for lo, hi in ws:
            m |= (df.index >= lo) & (df.index < hi)
        den = int((nf & m).sum())
        per_set[f"elig_nf_{key}"] = df["eligible"][nf & m].sum() / den if den else 0.0
    return {
        "wban": path.stem,
        "eligible_fraction": df["eligible"].mean(),
        "eligible_nonfrozen": df["eligible"][nf].mean(),
        "worst_season_set": min(per_set.values()),
        **per_set,
        "elig_sm5": df["elig_sm5"].mean(),
        "elig_sm10": df["elig_sm10"].mean(),
        "elig_dev_periods": df.loc[dev, "eligible"].mean(),
        "elig_test": df.loc[test, "eligible"].mean(),
        # "missing" = no usable reading (NaN/out of range/predictor missing), frozen hours not counted
        "test_missing": 1 - valid[test].mean(),
        "test_ineligible": 1 - df.loc[test, "eligible"].mean(),
        "frozen_frac": frozen.mean(),
        "valid_fraction": valid.mean(),
        "first_valid": df.index[valid.to_numpy()].min() if valid.any() else pd.NaT,
    }


def load_meta() -> pd.DataFrame:
    st = pd.read_csv(ROOT / CFG["data"]["raw_dir"] / "stations.tsv", sep="\t", dtype=str)
    st = st.rename(columns=str.lower)
    st["wban"] = st["wban"].str.zfill(5)
    st["name"] = (st["location"].fillna("") + " " + st["vector"].fillna("")).str.strip()
    return st[["wban", "state", "name", "latitude", "longitude", "elevation", "status"]].rename(
        columns={"name": "station", "elevation": "elevation_ft"})


# ---------------------------------------------------------------- selection
def haversine_km(a, b) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def dissim(r1, r2) -> float:
    d = haversine_km((r1.lat, r1.lon), (r2.lat, r2.lon)) / 500
    if np.isfinite(r1.sand_pct) and np.isfinite(r2.sand_pct):
        d += abs(r1.sand_pct - r2.sand_pct) / 20 + abs(r1.clay_pct - r2.clay_pct) / 20
    return d


def quotas(passing: pd.DataFrame) -> dict[str, int]:
    q = dict(CFG["stations"]["region_quota"])
    avail = passing["region"].value_counts().to_dict()
    spare = 0
    for r in q:
        if avail.get(r, 0) < q[r]:
            spare += q[r] - avail.get(r, 0)
            q[r] = avail.get(r, 0)
    while spare > 0:
        extra = {r: avail.get(r, 0) - q[r] for r in q}
        r = max(extra, key=extra.get)
        if extra[r] <= 0:
            break
        q[r] += 1
        spare -= 1
    return q


def select(cand: pd.DataFrame) -> pd.DataFrame:
    sc = CFG["stations"]
    passing = cand[cand["pass"]].copy()
    q = quotas(passing)
    chosen: list[pd.Series] = []
    roles: dict[str, str] = {}
    for reg in sc["region_quota"]:
        pool = passing[passing["region"] == reg].sort_values("eligible_fraction", ascending=False)
        picks: list[pd.Series] = []
        if reg in sc["dev_regions"] and q[reg] > 0:
            pin = sc.get("dev_pins", {}).get(reg)
            d = pool[pool["wban"] == pin].iloc[0] if pin in set(pool["wban"]) else \
                pool.sort_values("elig_dev_periods", ascending=False).iloc[0]
            picks.append(d)
            roles[d.wban] = "dev"
        elif q[reg] > 0:
            picks.append(pool.iloc[0])
        while len(picks) < q[reg]:
            best, best_s = None, -1.0
            pref = pool["test_missing"] <= sc["prefer_test_missing"]
            unused = ~pool["wban"].isin([p.wban for p in picks])
            ranked = pool[pref] if (pref & unused).any() else pool
            for _, r in ranked.iterrows():
                if any(r.wban == p.wban for p in picks):
                    continue
                if any(haversine_km((r.lat, r.lon), (c.lat, c.lon)) < sc["min_separation_km"]
                       for c in chosen + picks):
                    continue
                s = min(dissim(r, p) for p in picks)
                if s > best_s:
                    best, best_s = r, s
            if best is None and ranked is not pool:   # preferred set blocked by separation
                for _, r in pool.iterrows():
                    if any(r.wban == p.wban for p in picks) or any(
                            haversine_km((r.lat, r.lon), (c.lat, c.lon)) < sc["min_separation_km"]
                            for c in chosen + picks):
                        continue
                    s = min(dissim(r, p) for p in picks)
                    if s > best_s:
                        best, best_s = r, s
            if best is None:
                break
            picks.append(best)
        chosen += picks
    sel = pd.DataFrame(chosen)
    sel["role"] = sel["wban"].map(roles).fillna("heldout")
    order = {r: i for i, r in enumerate(sc["region_quota"])}
    sel = sel.sort_values(["role", "region", "eligible_fraction"],
                          key=lambda s: s.map(order) if s.name == "region" else s,
                          ascending=[True, True, False])
    return sel.reset_index(drop=True)


# ---------------------------------------------------------------- figures
def state_polygons():
    import shapefile  # pyshp
    if not STATES_ZIP.exists():
        STATES_ZIP.parent.mkdir(parents=True, exist_ok=True)
        STATES_ZIP.write_bytes(requests.get(STATES_URL, timeout=120).content)
    with zipfile.ZipFile(STATES_ZIP) as z:
        names = z.namelist()
        get = lambda ext: io.BytesIO(z.read(next(n for n in names if n.endswith(ext))))  # noqa: E731
        rd = shapefile.Reader(shp=get(".shp"), shx=get(".shx"), dbf=get(".dbf"))
        fields = [f[0] for f in rd.fields[1:]]
        for sr in rd.shapeRecords():
            rec = dict(zip(fields, sr.record))
            if rec["STUSPS"] in ("AK", "HI", "PR"):
                continue
            pts, parts = sr.shape.points, list(sr.shape.parts) + [len(sr.shape.points)]
            for a, b in zip(parts[:-1], parts[1:]):
                yield np.asarray(pts[a:b])


def fig_map(sel: pd.DataFrame, cand: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from figs.style import FULL, REGION_COLORS, apply, savefig
    apply()
    fig, ax = plt.subplots(figsize=(FULL, 3.9))
    k = math.cos(math.radians(38))
    for poly in state_polygons():
        ax.plot(poly[:, 0] * k, poly[:, 1], color="#bdbdbd", lw=0.4, zorder=1)
    other = cand[~cand["wban"].isin(sel["wban"])]
    ax.scatter(other.lon * k, other.lat, s=7, c="#d0d0d0", marker="o", lw=0, zorder=2,
               label="Screened, not selected")
    for reg, col in REGION_COLORS.items():
        for role, mk, sz in (("heldout", "o", 26), ("dev", "*", 120)):
            s = sel[(sel.region == reg) & (sel.role == role)]
            if len(s):
                ax.scatter(s.lon * k, s.lat, s=sz, c=col, marker=mk, edgecolors="black",
                           linewidths=0.5, zorder=3)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="s", ms=6, mfc=c, mec="none", label=r)
         for r, c in REGION_COLORS.items()]
    h += [Line2D([], [], ls="", marker="*", ms=10, mfc="white", mec="black", label="Development (5)"),
          Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="black", label="Held-out (20)"),
          Line2D([], [], ls="", marker="o", ms=3.5, mfc="#d0d0d0", mec="none", label="Not selected")]
    ax.legend(handles=h, loc="lower left", ncol=4, fontsize=7, handletextpad=0.3, columnspacing=1.0,
              bbox_to_anchor=(0.0, -0.22))
    ax.set_aspect("equal")
    ax.set_xlim(-125.5 * k, -66 * k)
    ax.set_ylim(24, 50)
    ax.axis("off")
    savefig(fig, "e1_station_map")


def monthly_coverage(sel: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for w in sel["wban"]:
        df = pd.read_parquet(PROC / f"{w}.parquet", columns=["eligible"])
        rows[w] = df["eligible"].resample("MS").mean()
    return pd.DataFrame(rows).T


def fig_coverage(sel: pd.DataFrame, cov: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from figs.style import FULL, apply, savefig
    apply()
    fig, ax = plt.subplots(figsize=(FULL, 4.3))
    m = cov.loc[sel["wban"]].to_numpy()
    im = ax.imshow(m, aspect="auto", cmap="cividis", vmin=0, vmax=1, interpolation="nearest")
    lab = [f"{r.state} {r.station}" + (" (dev)" if r.role == "dev" else "") for r in sel.itertuples()]
    ax.set_yticks(range(len(sel)), lab, fontsize=6.5)
    months = cov.columns
    yt = [i for i, t in enumerate(months) if t.month == 1]
    ax.set_xticks(yt, [str(months[i].year) for i in yt])
    for t, name in (("2022-01-01", ""), ("2023-01-01", ""), ("2023-07-01", "")):
        x = list(months).index(pd.Timestamp(t)) - 0.5
        ax.axvline(x, color="white", lw=1.2)
    for x0, x1, name in ((0, 36, "Train"), (36, 48, "Tune"), (48, 54, "Cal."), (54, 72, "Test (9 windows)")):
        ax.text((x0 + x1) / 2 - 0.5, -0.9, name, ha="center", va="bottom", fontsize=7)
    ndev = int((sel["role"] == "dev").sum())
    ax.axhline(ndev - 0.5, color="white", lw=1.2)
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Monthly eligible fraction")
    cb.ax.tick_params(labelsize=7)
    savefig(fig, "e1_coverage")


# ---------------------------------------------------------------- main
def main() -> None:
    with Run("e1", "python -m experiments.e1_stations") as run:
        meta = load_meta()
        rows = [station_metrics(p) for p in sorted(PROC.glob("*.parquet"))]
        cand = pd.DataFrame(rows).merge(meta, on="wban", how="left")
        idx = pd.read_csv(PROC / "index.csv", dtype={"wban": str})[["wban", "lat", "lon"]]
        cand = cand.merge(idx, on="wban", how="left")
        cand["region"] = [region_of(w, s, lo) for w, s, lo in zip(cand["wban"], cand["state"], cand["lon"])]
        e = CFG["eligibility"]
        checks = {
            "no region": cand["region"].isna(),
            f"eligible/non-frozen < {e['min_eligible_nonfrozen']}": cand["eligible_nonfrozen"] < e["min_eligible_nonfrozen"],
            f"eligible/all hours < {e['min_eligible_all']}": cand["eligible_fraction"] < e["min_eligible_all"],
            f"a test season set < {e['min_eligible_nonfrozen_per_season_set']}":
                cand["worst_season_set"] < e["min_eligible_nonfrozen_per_season_set"],
            f"test missing > {e['max_test_missing']}": cand["test_missing"] > e["max_test_missing"],
        }
        cand["pass"] = ~np.logical_or.reduce(list(checks.values()))
        cand["fail_reason"] = [
            "; ".join(k for k, v in checks.items() if v.iat[i]) for i in range(len(cand))]

        soil_rows = []
        for r in cand.itertuples():
            rec = soil.lookup(r.wban, r.lat, r.lon) if r.region else {}
            soil_rows.append({"wban": r.wban, **rec})
        cand = cand.merge(pd.DataFrame(soil_rows), on="wban", how="left")
        for c in ("sand_pct", "clay_pct", "silt_pct"):
            cand[c] = pd.to_numeric(cand.get(c), errors="coerce")

        rule_sel = select(cand)
        appr = CFG["stations"].get("approved")
        if appr:
            sel = cand[cand["wban"].isin(appr)].copy()
            sel["role"] = sel["wban"].map(appr)
            bad = sel.loc[~sel["pass"], "station"].tolist()
            assert not bad, f"approved stations fail screening: {bad}"
            assert len(sel) == len(appr), "approved WBAN missing from candidates"
            order = {r: i for i, r in enumerate(CFG["stations"]["region_quota"])}
            sel = sel.sort_values(["role", "region", "eligible_fraction"],
                                  key=lambda s: s.map(order) if s.name == "region" else s,
                                  ascending=[True, True, False]).reset_index(drop=True)
            diff_in = sorted(set(sel.wban) - set(rule_sel.wban))
            diff_out = sorted(set(rule_sel.wban) - set(sel.wban))
            run.note = f"approved list used; vs rule: +{diff_in} -{diff_out}; "
            print("approved list used; added vs rule:", diff_in, "removed vs rule:", diff_out)
        else:
            sel = rule_sel
        rule_sel[["wban", "station", "state", "region", "role"]].to_csv(run.dir / "rule_selection.csv", index=False)
        cov = monthly_coverage(sel)

        num = cand.select_dtypes("number").columns
        cand[num] = cand[num].apply(lambda s: s.map(lambda v: float(f"{v:.4g}") if pd.notna(v) else v))
        cand.sort_values(["region", "state", "station"]).to_csv(run.dir / "candidates.csv", index=False)
        cols = ["wban", "station", "state", "lat", "lon", "region", "role", "eligible_fraction",
                "eligible_nonfrozen", "worst_season_set",
                "elig_sm5", "elig_sm10", "elig_dev_periods", "elig_test", "test_missing",
                "frozen_frac", "texture", "sand_pct", "silt_pct", "clay_pct", "soil_mapunit",
                "soil_source", "elevation_ft"]
        sel = sel.merge(cand[["wban"] + [c for c in cols if c not in sel.columns]], on="wban", how="left") \
            if not set(cols) <= set(sel.columns) else sel
        out = sel[cols].copy()
        out[out.select_dtypes("number").columns] = out.select_dtypes("number").apply(
            lambda s: s.map(lambda v: float(f"{v:.4g}") if pd.notna(v) else v))
        out.to_csv(run.dir / "stations.csv", index=False)
        cov.columns = [c.strftime("%Y-%m") for c in cov.columns]
        cov.round(4).to_csv(run.dir / "monthly_coverage.csv")
        cov.columns = pd.to_datetime(cov.columns)
        fig_map(sel, cand[cand["region"].notna()])
        fig_coverage(sel, cov)
        npass = int(cand["pass"].sum())
        run.note += f"{len(cand)} screened, {npass} pass, {len(sel)} selected"
        print(run.note)
        print(out[["wban", "station", "state", "region", "role", "eligible_fraction",
                   "test_missing", "texture"]].to_string())


if __name__ == "__main__":
    main()
