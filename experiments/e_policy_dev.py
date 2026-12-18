"""B3 (policy part): development-only selection of the repair-interval ACI step and the gate.

Usage: python -m experiments.e_policy_dev [--low-priority]

1. ACI step for the repair intervals, gamma_int in {0.001, 0.005, 0.01, 0.05}:
   tune year at the development stations, SM5 hidden in B2 gap blocks (3-48 h, ~10%), detector =
   hybrid-v2 (selected). Coverage of [yhat +/- halfwidth] at hidden hours; pick the gamma whose
   coverage is closest to 1 - alpha = 0.90 on seeds {11, 23} (ties: narrower).
2. Gate tau_w (interval half-width) and tau_d (|yhat - LOCF|): tuning fault family
   injected as in B3; minimize fault-hour RMSE subject to normal-hour review burden <= 5% and
   normal-hour MAE <= 0.005, seeds {11, 23}.
3. conventional risk-aware policy threshold tau_r, same objective, conventional rules as the detector.
Report: all policies on seeds {37, 41, 53}. Output: results/e_policy_dev/<ts>/.

--riskaware-only: keep gamma_int and the gate from the previous run (results/e_policy_dev/latest) and
re-tune only tau_r (used for Re-freeze 1, after the conventional policy definition was corrected).
"""
from __future__ import annotations

import json
import sys
import time

if "--low-priority" in sys.argv:
    from experiments.common import low_priority
    low_priority(2)

import numpy as np
import pandas as pd

from experiments import e_detect_dev as D
from experiments.common import ROOT, Run
from experiments.e_recon_dev import LENGTHS, load_dev, sig4
from experiments.pipeline import Context, Segment, policies
from experiments.write_frozen import build
from faults import train_family as TF
from faults.placement import place_windows
from policy import gate as G

GAMMAS = [0.001, 0.005, 0.01, 0.05]
TAU_W = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, np.inf]
TAU_D = [0.01, 0.02, 0.03, 0.05, 0.1, np.inf]
TAU_R = [0.005, 0.01, 0.02, 0.05, 0.1, np.inf]


def jnum(v):
    return None if np.isinf(v) else float(v)


def main():
    riskaware_only = "--riskaware-only" in sys.argv
    cmd = "python -m experiments.e_policy_dev" + (" --low-priority" if "--low-priority" in sys.argv else "") + \
        (" --riskaware-only" if riskaware_only else "")
    prev = json.loads((ROOT / "results/e_policy_dev/latest/selected.json").read_text()) if riskaware_only else None
    with Run("e_policy_dev", cmd) as run:
        t0 = time.time()
        F = build(policy=False)
        st = load_dev()
        ctx = Context(F, st, with_cqr=False)
        alpha = F["intervals"]["alpha"]
        print(f"context {time.time()-t0:.0f}s", flush=True)

        # ---- 1. gamma_int on hidden gap blocks
        cov = []
        for seed in ([] if riskaware_only else D.CFG["seeds"]["fault_tune"]):
            for k, s in enumerate(st):
                rng = np.random.default_rng([seed, k])
                win = place_windows(s.eligible, s.split == "tune", LENGTHS, rng)
                hid = np.zeros(len(s.y), bool)
                for a, L in win:
                    hid[a:a + L] = True
                yobs = np.where(hid, np.nan, s.y)
                idx = np.flatnonzero(s.split == "tune")
                lo, hi = idx.min(), idx.max() + 1
                for g in GAMMAS:
                    seg = Segment(ctx, s.wban, s.df, yobs, lo, hi, gamma_int=g)
                    m = hid[lo:hi] & s.eligible[lo:hi]
                    err = np.abs(s.y[lo:hi] - seg.yhat)[m]
                    hw = seg.halfw[m]
                    cov.append({"seed": seed, "wban": s.wban, "gamma": g, "n": int(m.sum()),
                                "covered": int((err <= hw).sum()), "width_sum": float(np.sum(2 * hw))})
        if riskaware_only:
            gamma_int = prev["aci_gamma_int"]
        else:
            gamma_int = _select_gamma(cov, alpha, run)
        print(f"gamma_int {gamma_int} {time.time()-t0:.0f}s", flush=True)
        # ---- 2-3. gate and conventional tau_r on injected tuning faults
        segs = []
        for seed in D.CFG["seeds"]["fault_tune"]:
            for k, s in enumerate(st):
                rng = np.random.default_rng([seed, k, 7])           # same placement as B3
                win = place_windows(s.eligible, s.split == "tune", [TF.DEFAULT_LEN], rng)
                yobs, lab, _ = TF.inject(s.y, win, rng)
                idx = np.flatnonzero(s.split == "tune")
                lo, hi = idx.min(), idx.max() + 1
                seg = Segment(ctx, s.wban, s.df, yobs, lo, hi, gamma_int=gamma_int)
                scored = (s.split == "tune")[lo:hi] & s.eligible[lo:hi]
                segs.append({"seed": seed, "seg": seg, "truth": s.y[lo:hi], "fault": lab[lo:hi] > 0,
                             "scored": scored})
        print(f"segments {time.time()-t0:.0f}s", flush=True)
        sel = [d for d in segs if d["seed"] in D.SELECT_SEEDS]
        rep = [d for d in segs if d["seed"] in D.REPORT_SEEDS]

        def pooled(cases, fn):
            outs, stats = zip(*[fn(d) for d in cases])
            cat = lambda key: np.concatenate([d[key] for d in cases])
            return G.repair_metrics(np.concatenate(outs), np.concatenate(stats), cat("truth"), cat("fault"),
                                    cat("scored"))

        def gate_fn(tw, td):
            return lambda d: G.gated(d["seg"].alarm, _obs(d["seg"]), d["seg"].yhat, d["seg"].halfw, d["seg"].locf, tw, td)

        if riskaware_only:
            best = {"tau_w": np.inf if prev["gate"]["tau_w"] is None else prev["gate"]["tau_w"],
                    "tau_d": np.inf if prev["gate"]["tau_d"] is None else prev["gate"]["tau_d"]}
            best.update(pooled(sel, gate_fn(best["tau_w"], best["tau_d"])))
            feas = prev["gate"]["_feasible"]
        else:
            best, rows, feas = G.tune_gate(lambda tw, td: pooled(sel, gate_fn(tw, td)), TAU_W, TAU_D)
            sig4(pd.DataFrame(rows)).to_csv(run.dir / "gate_grid.csv", index=False)
        print("gate", {k: best[k] for k in ("tau_w", "tau_d", "rmse_fault", "review_burden_normal", "mae_normal")},
              "feasible", feas, flush=True)

        from experiments.pipeline import _locf_from

        def riskaware_fn(tr):
            return lambda d: G.risk_aware(d["seg"].rules[d["seg"].lo:d["seg"].hi], _obs(d["seg"]), d["seg"].rf,
                                          _locf_from(d["seg"], d["seg"].rules[d["seg"].lo:d["seg"].hi]), tr)

        best_r, rows_r, feas_r = G.tune_gate(lambda tr, _: pooled(sel, riskaware_fn(tr)), TAU_R, [0])
        sig4(pd.DataFrame(rows_r).drop(columns="tau_d").rename(columns={"tau_w": "tau_r"})).to_csv(
            run.dir / "riskaware_grid.csv", index=False)

        gate = {"tau_w": jnum(best["tau_w"]), "tau_d": jnum(best["tau_d"]), "_feasible": feas}
        riskaware = {"tau_r": jnum(best_r["tau_w"]), "_feasible": feas_r,
                 "_definition": "original baseline publication: on baseline-rules alarm, u = |RF-nolag - LOCF|; u <= tau_r -> repair "
                                "with LOCF, else abstain"}
        selected = {"note": "development only (tune 2022, tuning family)" + (
                        "; riskaware-only re-tune, gamma_int and gate carried over from " + prev.get("_run", "previous run")
                        if riskaware_only else ""), "aci_gamma_int": gamma_int,
                    "gate": gate, "risk_aware": riskaware}
        (run.dir / "selected.json").write_text(json.dumps(selected, indent=1))

        # ---- report all policies on report seeds (detector-driven and oracle)
        g_inf = {"tau_w": np.inf if gate["tau_w"] is None else gate["tau_w"],
                 "tau_d": np.inf if gate["tau_d"] is None else gate["tau_d"]}
        i_inf = {"tau_r": np.inf if riskaware["tau_r"] is None else riskaware["tau_r"]}
        acc = {}
        for d in rep:
            P = policies(d["seg"], g_inf, i_inf, fault=d["fault"])
            for name, (o, s_) in P.items():
                acc.setdefault(name, []).append((o, s_, d))
        out = []
        for name, lst in acc.items():
            m = G.repair_metrics(np.concatenate([x[0] for x in lst]), np.concatenate([x[1] for x in lst]),
                                 np.concatenate([x[2]["truth"] for x in lst]), np.concatenate([x[2]["fault"] for x in lst]),
                                 np.concatenate([x[2]["scored"] for x in lst]))
            out.append({"policy": name, **m})
        Rp = pd.DataFrame(out)
        sig4(Rp).to_csv(run.dir / "report_policies.csv", index=False)
        print(Rp[["policy", "rmse_all", "rmse_fault", "unresolved_fault", "review_burden_normal", "mae_normal",
                  "fp_damage_rmse"]].round(5).to_string())
        run.note = (f"gamma_int {gamma_int}; gate tau_w {gate['tau_w']} tau_d {gate['tau_d']} feasible {feas}; "
                    f"riskaware tau_r {riskaware['tau_r']} feasible {feas_r}")


def _select_gamma(cov, alpha, run):
    C = pd.DataFrame(cov)
    C["sel"] = C.seed.isin(D.SELECT_SEEDS)
    agg = C.groupby(["sel", "gamma"]).sum(numeric_only=True)
    agg["coverage"] = agg.covered / agg.n
    agg["mean_width"] = agg.width_sum / agg.n
    agg = agg.reset_index()
    sig4(agg[["sel", "gamma", "n", "coverage", "mean_width"]].replace({"sel": {True: "select", False: "report"}})
         .rename(columns={"sel": "seeds"})).to_csv(run.dir / "aci_gamma.csv", index=False)
    a_sel = agg[agg.sel].assign(dev=lambda d: (d.coverage - (1 - alpha)).abs()).sort_values(["dev", "mean_width"])
    print(agg.round(4).to_string(), flush=True)
    return float(a_sel.iloc[0].gamma)



def _obs(seg):
    y = seg.y_raw[seg.lo:seg.hi].astype(float)
    return np.where(np.isfinite(y) & (y >= 0) & (y <= 1), y, np.nan)


if __name__ == "__main__":
    main()
