"""B11 A4 (M8): Kingston paired-site check (evaluation only; nothing tuned, no labels created for scoring).

Usage: python -m experiments.b11_kingston_pair

For every event of the E3d case study (results/e3d_kingston_case/latest/events.csv: 129 rain-free SM5 jumps and
2 two-depth spikes at Kingston 1 W (54797), June-August 2024), compare the SM5 change at the paired USCRN site
Kingston 1 NW (54796, 1.1 km away, same processed data pipeline) over the same hour +/- 1 h.
  d_w   = SM5 change at Kingston 1 W in the event hour (from events.csv)
  d_nw  = the paired-site 1-h SM5 change in [t-1, t+1] with the largest magnitude in the SAME direction as d_w
Classes (fixed before looking at the result; thresholds in m3/m3):
  no_match   |d_nw| < 0.01 (fewer than 10 resolution steps) and paired SM5 present -> supports a sensor fault
  match      |d_nw| >= 0.5 |d_w| -> a real (natural) change seen at both sites
  partial    in between
  nw_missing paired SM5 missing in [t-1, t+1]
Also reports paired-site rain in the 6 h before t and the SM5 levels at both sites.
Outputs: results/b11_kingston_pair/<ts>/{events_paired.csv, summary.csv}.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import ROOT, Run
from experiments.heldout import load_station

W, NW = "54797", "54796"


def main() -> None:
    with Run("b11_kingston_pair", "python -m experiments.b11_kingston_pair") as run:
        E = pd.read_csv(ROOT / "results/e3d_kingston_case/latest/events.csv", parse_dates=["time"])
        a, b = load_station(W), load_station(NW)
        yw = pd.Series(a.df["SOIL_MOISTURE_5"].where(a.df.elig_sm5).to_numpy(float), index=a.df.index)
        yn = pd.Series(b.df["SOIL_MOISTURE_5"].where(b.df.elig_sm5).to_numpy(float), index=b.df.index)
        dn = yn.diff()
        rain_nw = b.df["P_CALC"].rolling(6, min_periods=1).sum().shift(1)
        rows = []
        for e in E.itertuples():
            t = e.time
            win = dn.reindex([t - pd.Timedelta(hours=1), t, t + pd.Timedelta(hours=1)])
            sgn = np.sign(e.d_sm5)
            same = win[np.sign(win) == sgn]
            dnw = float(same.abs().max()) * sgn if len(same) and same.notna().any() else 0.0
            if win.isna().all():
                cls = "nw_missing"
            elif abs(dnw) >= 0.5 * abs(e.d_sm5):
                cls = "match"
            elif abs(dnw) < 0.01:
                cls = "no_match"
            else:
                cls = "partial"
            rows.append({"time": t, "kind": e.kind, "d_sm5_kingston_1w": e.d_sm5, "d_sm5_kingston_1nw": dnw,
                         "max_abs_d_nw_any_sign": float(win.abs().max()) if win.notna().any() else np.nan,
                         "sm5_1w_before": yw.get(t - pd.Timedelta(hours=1), np.nan), "sm5_1w_at": yw.get(t, np.nan),
                         "sm5_1nw_at": yn.get(t, np.nan), "rain_6h_1nw_mm": rain_nw.get(t, np.nan), "class": cls})
        P = pd.DataFrame(rows)
        P.to_csv(run.dir / "events_paired.csv", index=False)
        S = P.groupby(["kind", "class"]).size().rename("n").reset_index()
        tot = P.groupby("class").size().rename("n").reset_index().assign(kind="all")
        S = pd.concat([S, tot], ignore_index=True)
        S["share"] = S.n / S.groupby("kind").n.transform("sum")
        S.to_csv(run.dir / "summary.csv", index=False)
        print(S.to_string())
        print("median |d| 1W", P.d_sm5_kingston_1w.abs().median(), "median |d| 1NW same-sign",
              P.d_sm5_kingston_1nw.abs().median())
        run.note = "; ".join(f"{r.kind} {r._2} {r.n}" for r in S.itertuples())


if __name__ == "__main__":
    main()
