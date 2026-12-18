"""E3: prediction-interval coverage on held-out (and development) test windows.

Usage: python -m experiments.e3_intervals [--smoke]

Protocol (no faults): in every scored test window, SM5 is hidden in gap blocks (3/6/12/24/48 h,
~10% of scored hours, test placement seeds). The online engine (hybrid-v2 detector, anchors at the
last non-alarmed value) produces lgbm_delta reconstructions at hidden hours. Intervals:
  split_cp      static normalized split conformal (development calibrate quantile)
  aci           ACI on the same scores, alpha_t updated on non-alarmed hours (frozen gamma_int)
  weighted_cp   covariate-shift weighted CP, density ratio fitted on the window's hidden-hour
                covariates (unlabeled)
  cqr           conformalized LightGBM quantile models
  local_recal_k split conformal recalibrated on the first k in {3, 7, 14} days of the window;
                those k days are never scored for that arm
Coverage target 1 - alpha = 0.90. Rows: every hidden scored hour (hourly.parquet).
Memory: one station at a time; peak process memory per station is logged in RUNLOG.md; if free RAM is
below 2 GB the run pauses before the next station (exits cleanly after 1 h of low memory).
Resumable: each station's hourly rows are cached in results/e3_intervals/_parts_<frozen hash>/;
a rerun with the same frozen.yaml skips cached stations (a killed run loses at most one station).
Outputs: coverage_overall.csv (by role and method; all hours and the post-14-day subset),
coverage_by_station.csv, rolling7d.csv, hourly.parquet; figs/e3_coverage.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.e_recon_dev import LENGTHS, sig4
from experiments.heldout import (SMOKE, HeldoutRun, dev_stations, fault_seeds, load_station, segments, setup,
                                 stations_to_run)
from experiments.pipeline import Context, Segment
from faults.placement import place_windows
from features.build import assemble
from intervals.local_recal import KS, LocalRecal, local_scores
from intervals.scale import scale_at
from intervals.split_cp import SplitCP
from intervals.weighted_cp import COVARIATES, WeightedCP

METHODS = ["split_cp", "aci", "weighted_cp", "cqr"] + [f"local_recal_{k}" for k in KS]


def main():
    F = setup()
    if "--fig-only" in sys.argv:          # redraw from the latest CSVs, no scoring
        from experiments.common import ROOT
        d = ROOT / "results/e3_intervals/latest"
        fig(pd.read_csv(d / "coverage_by_station.csv", dtype={"wban": str}),
            pd.read_csv(d / "rolling7d.csv", dtype={"wban": str}), F["intervals"]["alpha"])
        return
    with HeldoutRun("e3_intervals") as run:
        t0 = time.time()
        ctx = Context(F, dev_stations(), with_cqr=True)
        alpha = F["intervals"]["alpha"]
        gint = F["intervals"]["aci_gamma_int"]
        split = SplitCP(ctx.cal_scores, alpha)
        import gc
        from experiments.common import frozen_hash
        parts = (run.dir / "parts") if SMOKE else (run.dir.parent / f"_parts_{frozen_hash()}")
        parts.mkdir(parents=True, exist_ok=True)       # per-station cache: a killed run resumes here
        from experiments.common import runlog
        from experiments.memguard import MemoryPause, PeakSampler, free_gb, wait_for_ram
        sampler = PeakSampler()
        for ks, (wban, role) in enumerate(stations_to_run()):
            if (parts / f"{wban}.parquet").exists():
                print(f"{wban} cached", flush=True)
                continue
            try:
                waited = wait_for_ram(2.0, log=lambda m: print(f"{wban}: {m}", flush=True))
            except MemoryPause as e:
                runlog(f"e3_intervals station {wban}", 0, "paused-exit", f"{e}; finished stations cached in {parts.name}")
                raise SystemExit(f"stopping cleanly before {wban}: {e}")
            sampler.reset()
            ts = time.time()
            rows = []
            st = load_station(wban)
            for spec in segments(st, role):
                for seed in fault_seeds(F):
                    rng = np.random.default_rng([seed, ks, spec.window, 3])
                    cand = np.zeros(len(st.y), bool)
                    cand[spec.lo:spec.hi] = spec.scored
                    win = place_windows(st.eligible, cand, LENGTHS, rng)
                    hid = np.zeros(len(st.y), bool)
                    for a, L in win:
                        hid[a:a + L] = True
                    yobs = np.where(hid, np.nan, st.y)
                    seg = Segment(ctx, wban, st.df, yobs, spec.lo, spec.hi, gamma_int=gint)
                    lo, hi = spec.lo, spec.hi
                    m = hid[lo:hi] & spec.scored
                    if not m.any():
                        continue
                    t = np.arange(lo, hi)[m]
                    g = seg.gap[m]
                    wet = seg.wet[t]
                    s = scale_at(ctx.scale, g, wet)
                    yh = seg.yhat[m]
                    y = st.y[t]
                    hw = {"split_cp": split.q * s, "aci": seg.halfw[m]}
                    a = t - g
                    Xh = assemble(seg.st.F, seg.y, t, a, seg.med5, seg.iqr5)
                    wcp = WeightedCP(ctx.cal_X, ctx.cal_scores, alpha).fit_target(Xh[COVARIATES].to_numpy(float))
                    hw["weighted_cp"] = wcp.q(Xh[COVARIATES].to_numpy(float)) * s
                    clo, chi = ctx.cqr.interval(Xh, seg.y[a])
                    trusted = np.isfinite(seg.y) & ~seg.flag
                    row = pd.DataFrame({"wban": wban, "role": role, "window": spec.window, "seed": seed,
                                        "time": st.df.index[t], "gap": g, "wet": wet,
                                        "day": (t - lo) // 24})
                    for k_, v in hw.items():
                        row[f"cov_{k_}"] = np.abs(y - yh) <= v
                        row[f"w_{k_}"] = 2 * v
                    row["cov_cqr"] = (y >= clo) & (y <= chi)
                    row["w_cqr"] = chi - clo
                    for k in KS:
                        sc = local_scores(seg.pred.batch, seg.y, trusted, seg.wet, lo, k, ctx.scale,
                                          np.random.default_rng([seed, ks, spec.window, k]))
                        lr = LocalRecal(sc, alpha)
                        v = lr.q * s
                        ok = row["day"].to_numpy() >= k             # the k calibration days are not scored
                        row[f"cov_local_recal_{k}"] = np.where(ok, np.abs(y - yh) <= v, np.nan)
                        row[f"w_local_recal_{k}"] = np.where(ok, 2 * v, np.nan)
                    rows.append(row)
            pd.concat(rows, ignore_index=True).to_parquet(parts / f"{wban}.parquet")
            rows = st = seg = None
            gc.collect()
            pk, fr = sampler.peak_gb(), free_gb()
            if not SMOKE:
                runlog(f"e3_intervals station {wban}", time.time() - ts, "station done",
                       f"peak RSS {pk:.2f} GB; free RAM after {fr:.2f} GB; paused {waited:.0f} s before start")
            print(f"{wban} done {time.time()-t0:.0f}s peak {pk:.2f} GB free {fr:.2f} GB", flush=True)
        H = pd.concat([pd.read_parquet(f) for f in sorted(parts.glob("*.parquet"))], ignore_index=True)
        H.to_parquet(run.dir / "hourly.parquet")

        def summarize(df, keys):
            out = []
            for key, d in df.groupby(keys):
                key = key if isinstance(key, tuple) else (key,)
                for mth in METHODS:
                    c = d[f"cov_{mth}"].dropna()
                    out.append({**dict(zip(keys, key)), "method": mth, "n": len(c),
                                "coverage": c.astype(float).mean() if len(c) else np.nan,
                                "mean_width": d[f"w_{mth}"].replace(np.inf, np.nan).dropna().mean(),
                                "infinite_width_frac": float(np.isinf(d[f"w_{mth}"].dropna()).mean())})
            return pd.DataFrame(out)
        O = pd.concat([summarize(H, ["role"]).assign(subset="all"),
                       summarize(H[H.day >= max(KS)], ["role"]).assign(subset=f"day>={max(KS)}")])
        sig4(O).to_csv(run.dir / "coverage_overall.csv", index=False)
        S = summarize(H, ["role", "wban"])
        sig4(S).to_csv(run.dir / "coverage_by_station.csv", index=False)
        H["date"] = pd.to_datetime(H.time).dt.normalize()
        roll = []
        for (w, mth), d in [((w, m_), H[H.wban == w]) for w in H.wban.unique() for m_ in METHODS]:
            daily = d.groupby("date")[f"cov_{mth}"].agg(["sum", "count"])
            daily = daily.asfreq("D", fill_value=0)
            r = daily.rolling(7, min_periods=1).sum()
            roll.append(pd.DataFrame({"wban": w, "method": mth, "date": r.index,
                                      "coverage_7d": r["sum"] / r["count"].replace(0, np.nan), "n_7d": r["count"]}))
        sig4(pd.concat(roll)).to_csv(run.dir / "rolling7d.csv", index=False)
        if not SMOKE:
            fig(S, pd.concat(roll), alpha)
        piv = O[O.subset == "all"].pivot(index="method", columns="role", values="coverage")
        print(piv.round(3).to_string())
        run.note = "; ".join(f"{r.role} {r.method} cov {r.coverage:.3f}" for r in O[O.subset == "all"].itertuples())


def fig(S, roll, alpha):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from figs.style import COLORS, FULL, LABELS, apply, savefig
    apply()
    from experiments.heldout import short_names
    names = short_names()
    lab = {**LABELS, "split_cp": "Split CP (anchored + normalized)", "weighted_cp": "Weighted CP",
           "local_recal_7": "Local recal. (7 d)", "cqr": "CQR"}
    fig, (ax, ar) = plt.subplots(1, 2, figsize=(FULL, 2.6), gridspec_kw={"width_ratios": [3.2, 1]})
    order = S[S.method == "split_cp"].sort_values(["role", "coverage"]).wban.tolist()
    x = np.arange(len(order))
    for mth, mk in [("split_cp", "o"), ("aci", "s"), ("weighted_cp", "^"), ("local_recal_7", "d")]:
        v = S[S.method == mth].set_index("wban").loc[order, "coverage"]
        ax.plot(x, v, mk, ms=3.2, color=COLORS.get(mth, "0.5"), label=lab.get(mth, mth), ls="none")
    ax.axhline(1 - alpha, color="k", lw=0.6, ls="--")
    roles = S[S.method == "split_cp"].set_index("wban").loc[order, "role"]
    nd = int((roles == "dev").sum())
    if 0 < nd < len(order):
        ax.axvline(nd - 0.5, color="0.6", lw=0.6)
        ax.text(nd / 2 - 0.5, 0.715, "dev", ha="center", fontsize=7)
        ax.text((nd + len(order)) / 2 - 0.5, 0.715, "held-out", ha="center", fontsize=7)
    ax.set_xticks(x, [names.get(w, w) for w in order], rotation=90, fontsize=6)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylabel("Interval coverage")
    ax.set_ylim(0.7, 1.0)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7, frameon=False)
    ho = S[(S.method == "split_cp") & (S.role != "dev")]
    w = ho.loc[ho.coverage.idxmin(), "wban"]          # worst held-out station under split CP
    for mth in ("split_cp", "aci"):
        r = roll[(roll.wban == w) & (roll.method == mth) & (roll.n_7d >= 24)]
        ar.plot(pd.to_datetime(r.date), r.coverage_7d, ".", ms=1.2, color=COLORS.get(mth, "k"))
    ar.axhline(1 - alpha, color="k", lw=0.5, ls="--")
    ar.set_ylim(0, 1.02)
    ar.set_ylabel(f"7-day coverage, {names.get(w, w)}")
    ar.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    ar.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ar.tick_params(axis="x", labelsize=6, rotation=45)
    fig.tight_layout()
    savefig(fig, "e3_coverage")


if __name__ == "__main__":
    main()
