"""E3b: anatomy of the coverage fix, and an ACI step-size SENSITIVITY analysis.

Usage: python -m experiments.e3b_anatomy [--smoke] [--fig-only]

Same stations, gap-block protocol, placement seeds and frozen config (r1) as E3; nothing is
re-tuned. Interval steps, each adding one ingredient:
  step0   RF-nolag reconstruction + plain split CP on raw |residuals|          (conventional setup)
  step1   lgbm_delta (anchored) + plain split CP on raw |residuals|
  step2   lgbm_delta + gap/rain-normalized split CP                            (= E3 split_cp)
  step3a  step2 + ACI (frozen gamma_int = 0.001)                               (= E3 aci)
  step3b  step2 + covariate-shift weighted CP                                  (= E3 weighted_cp)
Raw calibration residuals come from the development calibrate split: RF-nolag on every eligible
hour; lgbm_delta on the same gap-sampled rows as the normalized scores.
SENSITIVITY ONLY (reported, never used for selection): ACI with gamma in {0.001, 0.005, 0.01}
for the repair intervals, replayed offline on the same residual stream (the detector is
unchanged because the interval ACI does not feed back into alarms).
Outputs: steps_overall.csv, steps_by_station.csv, aci_gamma_sensitivity.csv, hidden.parquet
(per hidden hour: y, both reconstructions, gap, wet, half-widths) -> used by e3c_kingston;
figs/e3b_anatomy.
"""
from __future__ import annotations

import gc
import sys
import time

import numpy as np
import pandas as pd

from experiments.e_recon_dev import LENGTHS, sig4
from experiments.heldout import (SMOKE, HeldoutRun, dev_stations, fault_seeds, load_station, segments, setup,
                                 short_names, stations_to_run)
from experiments.pipeline import Context, Segment
from faults.placement import place_windows
from features.build import RF_NOLAG_FEATURES, assemble
from intervals.aci import ACI, split_q
from intervals.scale import scale_at
from intervals.weighted_cp import COVARIATES, WeightedCP

STEPS = ["step0", "step1", "step2", "step3a", "step3b"]
STEP_LABEL = {"step0": "RF without lags +\nraw split CP\n(Conventional)", "step1": "Anchored LightGBM +\nraw split CP",
              "step2": "+ gap/rain-\nnormalized", "step3a": "+ ACI", "step3b": "+ weighted CP"}
GAMMAS = [0.001, 0.005, 0.01]


def raw_quantiles(ctx, dev, alpha):
    from experiments.pipeline import calibration_rows
    r = []
    for s in dev:
        m = (s.split == "calibrate") & s.eligible
        pred = ctx.rf.m.predict(s.F.loc[m, RF_NOLAG_FEATURES].fillna(-999))
        r.append(np.abs(s.y[m] - pred))
    q0 = split_q(np.concatenate(r), alpha)
    _, _, y, yh, _, _ = calibration_rows(ctx.lgbm, dev)
    q1 = split_q(np.abs(y - yh), alpha)
    return q0, q1


def replay_aci(seg, ctx, gamma, alpha):
    """Interval ACI replayed on the engine's residual stream: same update rule as run_online."""
    a = ACI(ctx.cal_scores, alpha, gamma)
    z, al = seg.o["z"], seg.alarm
    y = seg.y[seg.lo:seg.hi]
    fin = np.isfinite(y)
    q = np.empty(len(z))
    for i in range(len(z)):
        q[i] = a.q()
        if not al[i] and fin[i] and np.isfinite(z[i]):
            a.update(bool(abs(z[i]) > q[i]))
    return q * seg.o["scale"]


def main():
    F = setup()
    if "--fig-only" in sys.argv:
        from experiments.common import ROOT
        d = ROOT / "results/e3b_anatomy/latest"
        fig(pd.read_csv(d / "steps_by_station.csv", dtype={"wban": str}), F["intervals"]["alpha"])
        return
    with HeldoutRun("e3b_anatomy") as run:
        from experiments.common import frozen_hash, runlog
        from experiments.memguard import MemoryPause, PeakSampler, free_gb, wait_for_ram
        t0 = time.time()
        dev = dev_stations()
        ctx = Context(F, dev, with_cqr=False)
        alpha = F["intervals"]["alpha"]
        gint = F["intervals"]["aci_gamma_int"]
        q0, q1 = raw_quantiles(ctx, dev, alpha)
        q2 = split_q(ctx.cal_scores, alpha)
        print(f"raw q RF {q0:.4f}, raw q LGBM {q1:.4f}, normalized q {q2:.3f}", flush=True)
        parts = (run.dir / "parts") if SMOKE else (run.dir.parent / f"_parts_{frozen_hash()}")
        parts.mkdir(parents=True, exist_ok=True)
        sampler = PeakSampler()
        for ks, (wban, role) in enumerate(stations_to_run()):
            if (parts / f"{wban}.parquet").exists():
                print(f"{wban} cached", flush=True)
                continue
            try:
                waited = wait_for_ram(2.0, log=lambda m: print(f"{wban}: {m}", flush=True))
            except MemoryPause as e:
                runlog(f"e3b_anatomy station {wban}", 0, "paused-exit", str(e))
                raise SystemExit(f"stopping cleanly before {wban}: {e}")
            sampler.reset()
            ts = time.time()
            rows = []
            st = load_station(wban)
            for spec in segments(st, role):
                for seed in fault_seeds(F):
                    rng = np.random.default_rng([seed, ks, spec.window, 3])      # identical to E3
                    cand = np.zeros(len(st.y), bool)
                    cand[spec.lo:spec.hi] = spec.scored
                    win = place_windows(st.eligible, cand, LENGTHS, rng)
                    hid = np.zeros(len(st.y), bool)
                    for a, L in win:
                        hid[a:a + L] = True
                    seg = Segment(ctx, wban, st.df, np.where(hid, np.nan, st.y), spec.lo, spec.hi, gamma_int=gint)
                    m = hid[spec.lo:spec.hi] & spec.scored
                    if not m.any():
                        continue
                    t = np.arange(spec.lo, spec.hi)[m]
                    g = seg.gap[m]
                    wet = seg.wet[t]
                    s = scale_at(ctx.scale, g, wet)
                    Xh = assemble(seg.st.F, seg.y, t, t - g, seg.med5, seg.iqr5)
                    wcp = WeightedCP(ctx.cal_X, ctx.cal_scores, alpha).fit_target(Xh[COVARIATES].to_numpy(float))
                    row = pd.DataFrame({"wban": wban, "role": role, "window": spec.window, "seed": seed,
                                        "time": st.df.index[t], "gap": g, "wet": wet, "y": st.y[t],
                                        "yhat_lgbm": seg.yhat[m], "yhat_rf": seg.rf[m], "s": s,
                                        "hw_step0": q0, "hw_step1": q1, "hw_step2": q2 * s,
                                        "hw_step3a": seg.halfw[m],
                                        "hw_step3b": wcp.q(Xh[COVARIATES].to_numpy(float)) * s})
                    for gm in GAMMAS:
                        row[f"hw_aci_{gm}"] = replay_aci(seg, ctx, gm, alpha)[m]
                    assert np.allclose(row[f"hw_aci_{gint}"], row["hw_step3a"], equal_nan=True), "ACI replay mismatch"
                    rows.append(row)
            pd.concat(rows, ignore_index=True).to_parquet(parts / f"{wban}.parquet")
            rows = st = seg = None
            gc.collect()
            pk, fr = sampler.peak_gb(), free_gb()
            if not SMOKE:
                runlog(f"e3b_anatomy station {wban}", time.time() - ts, "station done",
                       f"peak RSS {pk:.2f} GB; free RAM after {fr:.2f} GB; paused {waited:.0f} s before start")
            print(f"{wban} done {time.time()-t0:.0f}s peak {pk:.2f} GB free {fr:.2f} GB", flush=True)
        H = pd.concat([pd.read_parquet(f) for f in sorted(parts.glob("*.parquet"))], ignore_index=True)
        H.to_parquet(run.dir / "hidden.parquet")
        err_l = (H.y - H.yhat_lgbm).abs()
        err_r = (H.y - H.yhat_rf).abs()
        cov = {"step0": err_r <= H.hw_step0}
        for k in STEPS[1:]:
            cov[k] = err_l <= H[f"hw_{k}"]
        for gm in GAMMAS:
            cov[f"aci_{gm}"] = err_l <= H[f"hw_aci_{gm}"]
        C = H[["wban", "role"]].copy()
        for k, v in cov.items():
            C[f"cov_{k}"] = v
            C[f"w_{k}"] = 2 * H[f"hw_{k}"]
        bys = []
        for (role, w), d in C.groupby(["role", "wban"]):
            for k in cov:
                bys.append({"role": role, "wban": w, "step": k, "n": len(d), "coverage": d[f"cov_{k}"].mean(),
                            "mean_width": d[f"w_{k}"].replace(np.inf, np.nan).mean()})
        S = pd.DataFrame(bys)
        names = short_names()
        S["station"] = S.wban.map(names)
        ov = []
        for (role, k), d in S.groupby(["role", "step"]):
            pooled = C[C.role == role]
            worst = d.loc[d.coverage.idxmin()]
            ov.append({"role": role, "step": k, "coverage": pooled[f"cov_{k}"].mean(),
                       "mean_width": pooled[f"w_{k}"].replace(np.inf, np.nan).mean(),
                       "median_station_coverage": d.coverage.median(), "worst_station": worst.station,
                       "worst_coverage": worst.coverage, "stations_below_0.85": int((d.coverage < 0.85).sum()),
                       "n_stations": len(d)})
        O = pd.DataFrame(ov)
        steps = O[O.step.isin(STEPS)].copy()
        steps["order"] = steps.step.map(STEPS.index)
        sig4(steps.sort_values(["role", "order"]).drop(columns="order")).to_csv(run.dir / "steps_overall.csv", index=False)
        sig4(S[S.step.isin(STEPS)].copy()).to_csv(run.dir / "steps_by_station.csv", index=False)
        sens = O[O.step.str.startswith("aci_")].assign(gamma=lambda d: d.step.str[4:].astype(float))
        sens.insert(0, "analysis", "SENSITIVITY ONLY - not used for selection (frozen gamma_int = %g)" % gint)
        sig4(sens.drop(columns="step").copy()).to_csv(run.dir / "aci_gamma_sensitivity.csv", index=False)
        if not SMOKE:
            fig(S[S.step.isin(STEPS)], alpha)
        print(steps.round(4).to_string())
        print(sens.round(4).to_string())
        run.note = "; ".join(f"{r.role} {r.step} cov {r.coverage:.3f} worst {r.worst_coverage:.3f} <0.85: "
                             f"{r.stations_below_0_85}" for r in steps.rename(columns={"stations_below_0.85":
                                                                                         "stations_below_0_85"}).itertuples())


def fig(S, alpha):
    import matplotlib.pyplot as plt
    from figs.style import FULL, OI, apply, savefig
    apply()
    fig, ax = plt.subplots(figsize=(FULL, 1.85))  # paper sets height=1.85in (B9 v2); drawn natively to avoid squashing
    rng = np.random.default_rng(0)
    for i, k in enumerate(STEPS):
        h = S[(S.step == k) & (S.role != "dev")].coverage.to_numpy()
        d = S[(S.step == k) & (S.role == "dev")].coverage.to_numpy()
        ax.boxplot(h, positions=[i], widths=0.45, showfliers=False, medianprops={"color": OI["vermillion"]},
                   boxprops={"color": "0.3"}, whiskerprops={"color": "0.3"}, capprops={"color": "0.3"})
        ax.plot(i + rng.uniform(-0.12, 0.12, len(h)), h, "o", ms=2.6, color=OI["blue"], alpha=0.8,
                label="held-out station" if i == 0 else None)
        ax.plot(np.full(len(d), i + 0.32), d, "x", ms=3.2, color=OI["grey"], label="development station" if i == 0 else None)
    ax.axhline(1 - alpha, color="k", lw=0.6, ls="--")
    ax.set_xticks(range(len(STEPS)), [STEP_LABEL[k] for k in STEPS], fontsize=7)
    ax.set_ylabel("Station coverage")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    savefig(fig, "e3b_anatomy")


if __name__ == "__main__":
    main()
