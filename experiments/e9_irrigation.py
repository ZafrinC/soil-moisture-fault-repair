"""E9: irrigation decisions under faults and repair policies (reads E4 series.parquet).

Usage: python -m experiments.e9_irrigation [--smoke]

For every station x test window x seed and every series (clean truth, faulty observed = policy
'none', each repair policy), two decision rules (irrigation/):
  trigger  hourly threshold = 30th percentile of the station's first 30 days of 2023 (raw SM5)
  bucket   FAO-56 single-layer bucket, daily decision, observed rain, Hargreaves ET0
Decisions are compared with those made on the clean truth: false and missed events, decision
accuracy, water over-applied (mm), stress hours. Unresolved (abstained) hours fall back to the last
trusted value (irrigation/fallback.py; methods.tex); hours with no value and no trusted history give
no decision.
Outputs: trigger.csv, bucket.csv (pooled by role x policy), *_by_station.csv; figs/e9_irrigation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import ROOT
from experiments.e_recon_dev import sig4
from experiments.heldout import SMOKE, HeldoutRun, load_station, setup, station_table
from irrigation import fao56_bucket as B
from irrigation import metrics as M
from irrigation import trigger as T
from irrigation.fallback import fill_unresolved

NONPOLICY = {"time", "truth", "obs", "label", "scored", "gated_status", "wban", "role", "window", "seed"}


def main():
    setup()
    with HeldoutRun("e9_irrigation") as run:
        src = (run.dir.parent / "e4_faults") if SMOKE else (ROOT / "results/e4_faults/latest")
        S = pd.read_parquet(src / "series.parquet")
        stab = station_table().set_index("wban")
        pols = [c for c in S.columns if c not in NONPOLICY and not c.startswith("st_")]
        trig, buck = [], []
        for wban, Sw in S.groupby("wban"):
            st = load_station(wban)
            thr = T.threshold(st.df["SOIL_MOISTURE_5"].where(st.df.elig_sm5))
            lat, tex = stab.loc[wban, "lat"], stab.loc[wban].get("texture", B.DEFAULT)
            for (win, seed), d in Sw.groupby(["window", "seed"]):
                idx = pd.DatetimeIndex(d.time)
                sc = d.scored.to_numpy()
                truth = d.truth.to_numpy(float)
                rain = st.df.P_CALC.reindex(idx)
                tair = st.df.T_HR_AVG.reindex(idx)
                bt = B.schedule(pd.Series(np.where(sc, truth, np.nan), index=idx), rain, tair, lat, tex)
                for p in pols:
                    y = d[p].to_numpy(float)
                    if f"st_{p}" in d:
                        y = fill_unresolved(y, d[f"st_{p}"].to_numpy(), d.obs.to_numpy(float))
                    tm = M.trigger_metrics(truth, y, thr, idx, sc)
                    trig.append({"wban": wban, "role": d.role.iloc[0], "window": win, "seed": seed, "policy": p, **tm})
                    bp = B.schedule(pd.Series(np.where(sc, y, np.nan), index=idx), rain, tair, lat, tex)
                    buck.append({"wban": wban, "role": d.role.iloc[0], "window": win, "seed": seed, "policy": p,
                                 **M.bucket_metrics(bt, bp)})
            print(wban, "done", flush=True)
        Tg, Bk = pd.DataFrame(trig), pd.DataFrame(buck)
        sig4(Tg.copy()).to_parquet(run.dir / "trigger_all.parquet")
        sig4(Bk.copy()).to_parquet(run.dir / "bucket_all.parquet")

        def agg(df, keys, mean_cols):
            g = df.groupby(keys)
            out = g[[c for c in df.columns if c not in keys + mean_cols + ["window", "seed", "wban", "role", "policy"]
                     and df[c].dtype != object]].sum()
            for c in mean_cols:
                out[c] = g[c].mean()
            return out.reset_index()
        sig4(agg(Tg, ["role", "policy"], ["decision_accuracy"])).to_csv(run.dir / "trigger.csv", index=False)
        sig4(agg(Bk, ["role", "policy"], ["decision_accuracy"])).to_csv(run.dir / "bucket.csv", index=False)
        sig4(agg(Tg, ["role", "wban", "policy"], ["decision_accuracy"])).to_csv(run.dir / "trigger_by_station.csv", index=False)
        sig4(agg(Bk, ["role", "wban", "policy"], ["decision_accuracy"])).to_csv(run.dir / "bucket_by_station.csv", index=False)
        if not SMOKE:
            fig(agg(Tg, ["role", "policy"], ["decision_accuracy"]), agg(Bk, ["role", "policy"], ["decision_accuracy"]))
        a = agg(Tg, ["role", "policy"], ["decision_accuracy"])
        print(a[["role", "policy", "false_events", "missed_events", "decision_accuracy", "stress_hours"]].to_string())
        run.note = "; ".join(f"{r.role} {r.policy} false {r.false_events} missed {r.missed_events}"
                             for r in a.itertuples() if r.policy in ("none", "always_locf", "gated_lgbm_aci"))


def fig(tg, bk):
    import matplotlib.pyplot as plt
    from figs.style import COLORS, FULL, LABELS, apply, savefig
    from experiments.e7_compare import NICE
    apply()
    tg, bk = tg[tg.role == "heldout"], bk[bk.role == "heldout"]
    pols = [p for p in ["none", "always_locf", "always_rf", "risk_aware", "always_lgbm", "gated_lgbm_aci",
                        "oracle_lgbm", "oracle_gated"] if p in set(tg.policy)]
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.2))
    x = np.arange(len(pols))
    t = tg.set_index("policy").loc[pols]
    b = bk.set_index("policy").loc[pols]
    axs[0].bar(x - 0.2, t.false_events, 0.4, label="false", color=COLORS.get("rules"))
    axs[0].bar(x + 0.2, t.missed_events, 0.4, label="missed", color=COLORS.get("hybrid"))
    axs[0].set_ylabel("Threshold-trigger events")
    axs[1].bar(x - 0.2, b.false_irrigation_days, 0.4, label="false", color=COLORS.get("rules"))
    axs[1].bar(x + 0.2, b.missed_irrigation_days, 0.4, label="missed", color=COLORS.get("hybrid"))
    axs[1].set_ylabel("FAO-56 bucket decision days")
    for ax in axs:
        ax.set_xticks(x, [NICE.get(p, p) for p in pols], rotation=30,
                      ha="right", fontsize=6)
    axs[0].legend(frameon=False)
    fig.tight_layout()
    savefig(fig, "e9_irrigation")


if __name__ == "__main__":
    import sys
    if "--fig-only" in sys.argv:
        d = ROOT / "results/e9_irrigation/latest"
        fig(pd.read_csv(d / "trigger.csv"), pd.read_csv(d / "bucket.csv"))
    else:
        main()
