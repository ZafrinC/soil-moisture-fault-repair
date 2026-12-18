"""Helpers shared by the held-out experiment scripts (E3-E10).

Every held-out script calls setup() first. setup() checks config/frozen.yaml against
config/frozen.sha256 and refuses to run on a mismatch (experiments.common.require_frozen).

--smoke  code-path check only: one DEVELOPMENT station, its 2022 tune year as the only segment,
         the TUNING fault family instead of the test family, outputs written to the scratchpad
         folder in $SMFR_SMOKE_DIR (never to results/, never logged as a result). No held-out
         station and no test window is touched in smoke mode.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data import splits
from experiments.common import ROOT, Run, require_frozen
from models import reconstructors as R

SMOKE = "--smoke" in sys.argv


@dataclass
class SegSpec:
    wban: str
    role: str           # dev / held-out
    window: int         # 1..9 (0 in smoke mode)
    lo: int
    hi: int
    scored: np.ndarray  # over [lo, hi): eligible truth and past the warm-up


def setup():
    if SMOKE:
        from experiments.write_frozen import build
        f = ROOT / "config/frozen.yaml"
        F = require_frozen() if f.exists() else build(policy=True)
    else:
        F = require_frozen()
    return F


def station_table() -> pd.DataFrame:
    return pd.read_csv(ROOT / "results/e1/latest/stations.csv", dtype={"wban": str})


def dev_stations() -> list[R.Station]:
    t = station_table()
    return [load_station(w) for w in t.loc[t.role == "dev", "wban"]]


def load_station(wban: str) -> R.Station:
    import yaml
    cfg = yaml.safe_load((ROOT / "config/base.yaml").read_text())
    return R.Station(wban, pd.read_parquet(ROOT / cfg["data"]["processed_dir"] / f"{wban}.parquet"))


def stations_to_run(limit: int | None = None):
    t = station_table()
    if SMOKE:
        t = t[t.role == "dev"].head(1)
    return list(t[["wban", "role"]].itertuples(index=False, name=None))[:limit]


def segments(st: R.Station, role: str) -> list[SegSpec]:
    idx = st.df.index
    if SMOKE:
        pos = np.flatnonzero(st.split == "tune")
        lo, hi = pos.min(), pos.max() + 1
        return [SegSpec(st.wban, role, 0, lo, hi, st.eligible[lo:hi].copy())]
    wid = splits.window_id(idx).to_numpy()
    sc = splits.scored_mask(idx).to_numpy()
    out = []
    for k in range(1, 10):
        pos = np.flatnonzero(wid == k)
        if not len(pos):
            continue
        lo, hi = pos.min(), pos.max() + 1
        out.append(SegSpec(st.wban, role, k, lo, hi, (sc & st.eligible)[lo:hi]))
    return out


def fault_seeds(F) -> list[int]:
    return F["data"]["seeds"]["fault_tune"][:1] if SMOKE else F["data"]["seeds"]["fault_test"]


class HeldoutRun:
    """Run wrapper: real runs go to results/<exp>/<ts>/ with RUNLOG; smoke runs to the scratchpad."""

    def __init__(self, exp: str):
        self.exp = exp

    def __enter__(self):
        if SMOKE:
            d = Path(os.environ.get("SMFR_SMOKE_DIR", ROOT / ".smoke")) / self.exp
            d.mkdir(parents=True, exist_ok=True)
            self.dir = d
            self.note = ""
            return self
        self.run = Run(self.exp, "python -m experiments." + self.exp + " " + " ".join(sys.argv[1:]))
        r = self.run.__enter__()
        self.dir = r.dir
        return self

    def __exit__(self, et, ev, tb):
        if SMOKE:
            print(f"[smoke] {self.exp}: outputs in {self.dir} ({'FAILED' if et else 'ok'})")
            return False
        self.run.note = getattr(self, "note", "")
        return self.run.__exit__(et, ev, tb)


def inject_sm5(st: R.Station, spec: SegSpec, seed: int, k_station: int, types=None, lengths=None, magnitude=None,
               df_base: pd.DataFrame | None = None):
    """Inject SM5 (and, for correlated faults, SM10) faults into one segment.
    Real runs: test family. Smoke: tuning family (no SM10 change).
    Returns (df_obs, y5_obs, label over [lo, hi), records with absolute starts, type names)."""
    rng = np.random.default_rng([seed, k_station, spec.window])
    cand = np.zeros(len(st.y), bool)
    cand[spec.lo:spec.hi] = spec.scored
    if SMOKE:
        from faults import train_family as TF
        from faults.placement import place_windows
        win = place_windows(st.eligible, cand, [TF.DEFAULT_LEN], rng)
        y5, lab, recs = TF.inject(st.y, win, rng)
        return (st.df if df_base is None else df_base), y5, lab[spec.lo:spec.hi], recs, TF.TYPES
    from faults import test_family as XF
    win = XF.place(st.eligible, cand, st.F["rain_1h"].to_numpy(), rng, types=types or XF.TYPES, lengths=lengths)
    y10 = st.df["SOIL_MOISTURE_10"].where(st.df["elig_sm10"]).to_numpy(float)
    y5, y10o, lab, recs = XF.inject(st.y, y10, win, rng, magnitude=magnitude)
    df = st.df if df_base is None else df_base
    if np.any(np.isfinite(y10o) & (np.abs(np.nan_to_num(y10o) - np.nan_to_num(y10)) > 1e-9)):
        df = df.copy()
        df["SOIL_MOISTURE_10"] = np.where(np.isfinite(y10o), y10o, df["SOIL_MOISTURE_10"]).astype("float32")
    return df, y5, lab[spec.lo:spec.hi], recs, XF.TYPES


def short_name(station: str, state: str) -> str:
    """'Kingston 1 W' + 'RI' -> 'Kingston RI' (drops the distance/direction suffix)."""
    words = []
    for w in str(station).split():
        if any(ch.isdigit() for ch in w):
            break
        words.append(w)
    return " ".join(words) + " " + state


def short_names() -> dict:
    t = station_table()
    return {r.wban: short_name(r.station, r.state) for r in t.itertuples()}
