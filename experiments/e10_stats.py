"""E10: statistics for the held-out comparisons.

Usage: python -m experiments.e10_stats [--smoke]

1. Per-station paired Wilcoxon signed-rank tests over the 20 held-out stations, proposed vs each
   baseline, Holm correction within each metric family; effect size = median paired difference
   (proposed - baseline):
     detection macro-F1  hybrid_v2 vs every other detector          (E4 detection_by_station)
     fault-hour RMSE     gated_lgbm_aci vs every other policy        (E4 repair_by_station)
     trigger accuracy    gated_lgbm_aci vs every other policy        (E9 trigger_by_station)
2. 24 h block bootstrap (1000 replicates) 95% CI, within each station, of the fault-hour RMSE
   difference gated_lgbm_aci - baseline on hours where both have a value (E4 series).
Outputs: wilcoxon.csv, bootstrap_ci.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from experiments.common import ROOT
from experiments.e_recon_dev import sig4
from experiments.heldout import SMOKE, HeldoutRun, setup

B = 1000
BASELINES = ["none", "always_locf", "always_rf", "always_lgbm", "risk_aware"]


def src(run, exp, f):
    return (run.dir.parent / exp / f) if SMOKE else (ROOT / f"results/{exp}/latest/{f}")


def paired(df, key, metric, proposed, higher_better, family):
    out = []
    w = df.pivot_table(index="wban", columns=key, values=metric)
    for b in [c for c in w.columns if c != proposed]:
        d = (w[proposed] - w[b]).dropna()
        p = wilcoxon(d).pvalue if len(d) >= 5 and (d != 0).any() else np.nan
        out.append({"family": family, "metric": metric, "proposed": proposed, "baseline": b, "n_stations": len(d),
                    "median_diff": float(d.median()) if len(d) else np.nan,
                    "proposed_better_stations": int(((d > 0) if higher_better else (d < 0)).sum()), "p": p})
    o = pd.DataFrame(out)
    ok = o.p.notna()
    o["p_holm"] = np.nan
    if ok.any():
        o.loc[ok, "p_holm"] = multipletests(o.loc[ok, "p"], method="holm")[1]
    return o


def block_ci(e_p, e_b, day, rng):
    days = np.unique(day)
    diff = np.sqrt(np.mean(e_p ** 2)) - np.sqrt(np.mean(e_b ** 2))
    groups = [np.flatnonzero(day == d) for d in days]
    reps = np.empty(B)
    for i in range(B):
        pick = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        reps[i] = np.sqrt(np.mean(e_p[pick] ** 2)) - np.sqrt(np.mean(e_b[pick] ** 2))
    return diff, *np.percentile(reps, [2.5, 97.5])


def main():
    setup()
    with HeldoutRun("e10_stats") as run:
        role = "dev" if SMOKE else "heldout"
        D = pd.read_csv(src(run, "e4_faults", "detection_by_station.csv"), dtype={"wban": str})
        Rp = pd.read_csv(src(run, "e4_faults", "repair_by_station.csv"), dtype={"wban": str})
        tests = [paired(D[D.role == role], "detector", "macro_f1", "hybrid_v2", True, "detection"),
                 paired(Rp[(Rp.role == role) & Rp.policy.isin(BASELINES + ["gated_lgbm_aci"])], "policy",
                        "rmse_fault", "gated_lgbm_aci", False, "repair")]
        try:
            Tg = pd.read_csv(src(run, "e9_irrigation", "trigger_by_station.csv"), dtype={"wban": str})
            tests.append(paired(Tg[(Tg.role == role) & Tg.policy.isin(BASELINES + ["gated_lgbm_aci"])], "policy",
                                "decision_accuracy", "gated_lgbm_aci", True, "irrigation"))
        except FileNotFoundError:
            pass
        W = pd.concat(tests, ignore_index=True)
        sig4(W.copy()).to_csv(run.dir / "wilcoxon.csv", index=False)
        S = pd.read_parquet(src(run, "e4_faults", "series.parquet"))
        S = S[(S.role == role) & S.scored & (S.label > 0)]
        rng = np.random.default_rng(42)
        ci = []
        for wban, d in S.groupby("wban"):
            day = (pd.to_datetime(d.time).astype("int64") // (24 * 3600 * 10**9)).to_numpy()
            ep = d.gated_lgbm_aci.to_numpy(float) - d.truth.to_numpy(float)
            for b in BASELINES:
                eb = d[b].to_numpy(float) - d.truth.to_numpy(float)
                ok = np.isfinite(ep) & np.isfinite(eb)
                if ok.sum() < 24:
                    continue
                diff, lo, hi = block_ci(ep[ok], eb[ok], day[ok], rng)
                ci.append({"wban": wban, "baseline": b, "n_hours": int(ok.sum()), "rmse_diff": diff,
                           "ci_low": lo, "ci_high": hi})
        sig4(pd.DataFrame(ci)).to_csv(run.dir / "bootstrap_ci.csv", index=False)
        print(W.round(4).to_string())
        run.note = "; ".join(f"{r.metric} vs {r.baseline}: median diff {r.median_diff:.4f}, p_holm {r.p_holm:.3g}"
                             for r in W.itertuples())


if __name__ == "__main__":
    main()
