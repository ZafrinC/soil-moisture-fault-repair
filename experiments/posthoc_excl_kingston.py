"""POST HOC, SENSITIVITY ONLY: summary rows for "held-out excluding Kingston RI (54797)".

Usage: python -m experiments.posthoc_excl_kingston

Kingston stays in every main result (decision 2026-12-17, after the E3 Kingston diagnosis). This
script only adds one extra row group, role = "heldout_excl_kingston", to the summary tables of
the experiments that have finished (E3, E3b, E4, E9), recomputed from their saved per-hour or
per-case outputs with exactly the same aggregation. Nothing is re-run or re-fitted.
Outputs (results/posthoc_excl_kingston/<ts>/): <exp>_<table>.csv = the original table rows plus the
extra rows, with a column `analysis` marking them "post hoc, sensitivity only".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import ROOT
from experiments.e_recon_dev import sig4
from experiments.heldout import HeldoutRun, setup

KINGSTON = "54797"
ROLE = "heldout_excl_kingston"
TAG = "post hoc, sensitivity only (Kingston RI excluded)"


def _ho(df):
    return df[(df.role == "heldout") & (df.wban.astype(str) != KINGSTON)].assign(role=ROLE)


def _out(run, name, orig, extra):
    orig = orig.assign(analysis="main")
    extra = extra.assign(analysis=TAG)
    sig4(pd.concat([orig, extra], ignore_index=True)).to_csv(run.dir / f"{name}.csv", index=False)
    print(f"{name}: +{len(extra)} rows")


def e3(run):
    d = ROOT / "results/e3_intervals/latest"
    if not (d / "hourly.parquet").exists():
        return
    from experiments.e3_intervals import KS, METHODS
    H = _ho(pd.read_parquet(d / "hourly.parquet"))
    rows = []
    for sub, Hs in [("all", H), (f"day>={max(KS)}", H[H.day >= max(KS)])]:
        for m in METHODS:
            c = Hs[f"cov_{m}"].dropna()
            w = Hs[f"w_{m}"].dropna()
            rows.append({"role": ROLE, "method": m, "n": len(c), "coverage": c.astype(float).mean(),
                         "mean_width": w.replace(np.inf, np.nan).dropna().mean(),
                         "infinite_width_frac": float(np.isinf(w).mean()), "subset": sub})
    _out(run, "e3_coverage_overall", pd.read_csv(d / "coverage_overall.csv"), pd.DataFrame(rows))


def e3b(run):
    d = ROOT / "results/e3b_anatomy/latest"
    if not (d / "hidden.parquet").exists():
        return
    from experiments.e3b_anatomy import GAMMAS, STEPS
    H = _ho(pd.read_parquet(d / "hidden.parquet"))
    S = _ho(pd.read_csv(d / "steps_by_station.csv", dtype={"wban": str}))
    el, er = (H.y - H.yhat_lgbm).abs(), (H.y - H.yhat_rf).abs()
    rows = []
    for k in STEPS + [f"aci_{g}" for g in GAMMAS]:
        cov = (er if k == "step0" else el) <= H[f"hw_{k}"]
        r = {"role": ROLE, "step": k, "coverage": cov.mean(),
             "mean_width": (2 * H[f"hw_{k}"]).replace(np.inf, np.nan).mean()}
        if k in STEPS:
            s = S[S.step == k]
            w = s.loc[s.coverage.idxmin()]
            r.update({"median_station_coverage": s.coverage.median(), "worst_station": w.station,
                      "worst_coverage": w.coverage, "stations_below_0.85": int((s.coverage < 0.85).sum()),
                      "n_stations": len(s)})
        else:
            per = H.assign(c=cov).groupby("wban").c.mean()
            r.update({"median_station_coverage": per.median(), "worst_coverage": per.min(),
                      "stations_below_0.85": int((per < 0.85).sum()), "n_stations": len(per), "gamma": float(k[4:])})
        rows.append(r)
    R = pd.DataFrame(rows)
    _out(run, "e3b_steps_overall", pd.read_csv(d / "steps_overall.csv"), R[R.step.isin(STEPS)])
    sens = pd.read_csv(d / "aci_gamma_sensitivity.csv").drop(columns="analysis")
    _out(run, "e3b_aci_gamma_sensitivity", sens, R[~R.step.isin(STEPS)].drop(columns="step"))


def e4(run):
    d = ROOT / "results/e4_faults/latest"
    if not (d / "detection_counts.pkl").exists():
        return
    from experiments.pipeline import finalize
    from faults import test_family as XF
    from policy import gate as G
    Dt = _ho(pd.read_pickle(d / "detection_counts.pkl"))
    cols = ["role", "detector", "far", "precision", "recall", "f1", "macro_f1", "fp", "clean_hours"]
    det = pd.DataFrame([{"role": ROLE, "detector": k, **finalize(list(g.counts), XF.TYPES)}
                        for k, g in Dt.groupby("detector")])
    _out(run, "e4_detection_overall", pd.read_csv(d / "detection_overall.csv"), det[cols])
    S = _ho(pd.read_parquet(d / "series.parquet"))
    pols = [c[3:] for c in S.columns if c.startswith("st_")]
    rep = [{"role": ROLE, "policy": p, **G.repair_metrics(S[p].to_numpy(float), S[f"st_{p}"].to_numpy(),
                                                         S.truth.to_numpy(float), S.label.to_numpy() > 0,
                                                         S.scored.to_numpy())} for p in pols]
    _out(run, "e4_repair_overall", pd.read_csv(d / "repair_overall.csv"), pd.DataFrame(rep))


def e9(run):
    d = ROOT / "results/e9_irrigation/latest"
    if not (d / "trigger_all.parquet").exists():
        return
    for name in ("trigger", "bucket"):
        A = _ho(pd.read_parquet(d / f"{name}_all.parquet"))
        num = [c for c in A.columns if c not in ("window", "seed", "wban", "role", "policy", "decision_accuracy")
               and A[c].dtype != object]
        g = A.groupby("policy")
        out = g[num].sum()
        out["decision_accuracy"] = g.decision_accuracy.mean()
        _out(run, f"e9_{name}", pd.read_csv(d / f"{name}.csv"), out.reset_index().assign(role=ROLE))


def main():
    setup()
    with HeldoutRun("posthoc_excl_kingston") as run:
        for f in (e3, e3b, e4, e9):
            f(run)
        run.note = "post hoc sensitivity rows (Kingston excluded) for finished experiments"


if __name__ == "__main__":
    main()
