"""B11 part B3: score the reconstructor variants (frozen r3) on held-out and fresh stations.

Usage: python -m experiments.b11_variants_score --set original|fresh
  original  the 5 development (in-distribution reference, anatomy markers) + 20 held-out stations
  fresh     the 33 fresh stations (Asheville 8 SSW same-site control excluded)

Protocol = E3/E3b gap blocks (identical placement rng [seed, station index, window, 3], test seeds 101-505, the 9
test windows). The frozen hybrid-v2 pipeline (Segment) runs on the series with hidden blocks and fixes, for every
hour, the anchor a = t - gap that the online engine uses. EVERY variant is then evaluated at the same hidden hours
from the same anchors, so variants differ only in the model:
  rf_nolag (conventional, no anchor), rf_abs, rf_delta, lgbm_abs, lgbm_delta (proposed; exact frozen predictions),
  arx (ARX(p)), kalman_filter (causal local-level filter), locf (anchor value).
Intervals per variant, each calibrated on the development calibrate split with that variant's own residuals
(same gap-sampled rows and seed as intervals/scale.py): raw split CP on |r| (no normalization), normalized split CP
(|r| / s_v(gap, wet), s_v fitted per variant), ACI (gamma_int 0.001) replayed on that variant's normalized
residuals at the hours the engine updates (non-alarmed, observed). Weighted CP for lgbm_delta as in E3.
Outputs: hidden.parquet, recon_overall.csv, recon_by_gap.csv (gap block length), recon_by_station.csv,
intervals_overall.csv, intervals_by_station.csv, paired_rmse.csv (lgbm_delta vs each variant, Wilcoxon over
stations), anatomy_steps.csv; figs/e3b_anatomy_2x2 (original set).
"""
from __future__ import annotations

import argparse
import gc
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.b10_score import station_list
from experiments.common import ROOT, Run, frozen_hash, require_frozen, runlog
from experiments.e3b_anatomy import raw_quantiles
from experiments.e_recon_dev import LENGTHS, sig4
from experiments.heldout import dev_stations, load_station, segments, short_names, station_table
from experiments.memguard import MemoryPause, PeakSampler, free_gb, wait_for_ram
from experiments.pipeline import Context, Segment
from faults.placement import place_windows
from features.build import assemble
from intervals.aci import ACI, split_q
from intervals.scale import GMAX, fit_scale, scale_at, wet_mask
from intervals.weighted_cp import COVARIATES, WeightedCP
from models import reconstructors as R
from models.variants import ARX, KalmanFilter, TreeModel

VARIANTS = ["rf_nolag", "rf_abs", "rf_delta", "lgbm_abs", "lgbm_delta", "arx", "kalman_filter", "locf"]
TREES = {"rf_abs": ("rf", "abs"), "rf_delta": ("rf", "delta"), "lgbm_abs": ("lgbm", "abs")}
STEPS = [("conventional", "rf_nolag", "raw"), ("rf_abs", "rf_abs", "raw"), ("rf_delta", "rf_delta", "raw"),
         ("lgbm_abs", "lgbm_abs", "raw"), ("lgbm_delta", "lgbm_delta", "raw"), ("+normalized", "lgbm_delta", "split"),
         ("+ACI", "lgbm_delta", "aci"), ("+weighted CP", "lgbm_delta", "wcp")]
STEP_LABEL = {"conventional": "RF without lags\n+ raw split CP\n(conventional)", "rf_abs": "RF\nabsolute",
              "rf_delta": "RF\ndelta", "lgbm_abs": "LightGBM\nabsolute", "lgbm_delta": "LightGBM\ndelta",
              "+normalized": "+ gap/rain-\nnormalized", "+ACI": "+ ACI", "+weighted CP": "+ weighted CP"}


class Models:
    """Variants fitted on development data with frozen r3 settings, plus per-variant development calibration."""

    def __init__(self, F, ctx, dev):
        V = F["reconstructors"]["b11_variants"]
        data = R.training_rows(dev, "train", np.random.default_rng(42))
        self.m = {k: TreeModel(*TREES[k], **V[k]).fit(dev, data=data) for k in TREES}
        self.m["arx"] = ARX(V["arx"]["p"]).fit(dev)
        self.m["kalman_filter"] = KalmanFilter(V["kalman_filter"]["q"], V["kalman_filter"]["r"])
        self.ctx, self.alpha = ctx, F["intervals"]["alpha"]
        self.cal = {v: self._calibrate(v, dev) for v in VARIANTS}
        assert np.allclose(self.cal["lgbm_delta"]["scale"], ctx.scale), "lgbm_delta calibration differs from frozen"
        assert np.allclose(self.cal["lgbm_delta"]["scores"], ctx.cal_scores), "lgbm_delta scores differ from frozen"
        self.cal["lgbm_delta"]["scores"] = ctx.cal_scores

    def _pred_dev(self, v, st, tpos, apos):
        tr = st.trusted0
        if v == "lgbm_delta":
            return self.ctx.lgbm.predict_rows(st, tr, tpos, apos)
        if v == "rf_nolag":
            return self.ctx.rf.m.predict(st.F.iloc[tpos][R.RF_NOLAG_FEATURES].fillna(-999))
        if v == "locf":
            return st.y[apos]
        return self.m[v].predict_rows(st, tr, tpos, apos)

    def _calibrate(self, v, dev):
        rng = np.random.default_rng(42)          # identical row sampling to intervals/scale.calibration_residuals
        rows = []
        for st in dev:
            tpos = np.repeat(np.flatnonzero((st.split == "calibrate") & st.eligible), 2)
            g = R.sample_gaps(rng, len(tpos), gmax=GMAX)
            apos = tpos - g
            ok = apos >= 0
            ok[ok] &= st.trusted0[apos[ok]]
            tpos, apos = tpos[ok], apos[ok]
            yh = np.clip(self._pred_dev(v, st, tpos, apos), 0, 1) if v != "lgbm_delta" else self._pred_dev(v, st, tpos, apos)
            rows.append(pd.DataFrame({"g": tpos - apos, "wet": wet_mask(st.F)[tpos], "r": st.y[tpos] - yh}))
        res = pd.concat(rows, ignore_index=True)
        scale = fit_scale(res)
        sc = (res.r.abs() / scale_at(scale, res.g, res.wet)).to_numpy()
        return {"scale": scale, "scores": sc, "q_raw": split_q(res.r.abs().to_numpy(), self.alpha),
                "q_norm": split_q(sc, self.alpha)}

    def predict(self, v, seg, t, a, clip=True):
        """clip=False gives the raw prediction used for the engine's normalized residual z (as in run_online)."""
        cl = (lambda x: np.clip(x, 0, 1)) if clip else (lambda x: x)
        if v == "lgbm_delta":
            return cl(seg.pred.batch(t, a))
        if v == "rf_nolag":
            return seg.ctx.rf.m.predict(seg.st.F.iloc[t][R.RF_NOLAG_FEATURES].fillna(-999))
        if v == "locf":
            return seg.y[a]
        if v in TREES:
            return cl(self.m[v].predict_X(assemble(seg.st.F, seg.y, t, a, seg.med5, seg.iqr5)))
        trusted = np.isfinite(seg.y) & ~seg.flag
        trusted[seg.lo:seg.hi] &= ~seg.alarm
        st2 = SimpleNamespace(y=seg.y, F=seg.st.F)
        return cl(self.m[v].predict_rows(st2, trusted, t, a))


def aci_replay(seg, z, gamma, cal_scores, alpha):
    a = ACI(cal_scores, alpha, gamma)
    al = seg.alarm
    y = seg.y[seg.lo:seg.hi]
    fin = np.isfinite(y) & (y >= 0) & (y <= 1)
    q = np.empty(len(al))
    for i in range(len(al)):
        q[i] = a.q()
        if not al[i] and fin[i] and np.isfinite(z[i]):
            a.update(bool(abs(z[i]) > q[i]))
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["original", "fresh"])
    args = ap.parse_args()
    F = require_frozen()
    if int(F.get("revision", 0)) < 3 or "b11_variants" not in F["reconstructors"]:
        raise SystemExit("frozen revision 3 with reconstructors.b11_variants is required (re-freeze first)")
    exp = f"b11_variants_{args.set}"
    with Run(exp, f"python -m experiments.b11_variants_score --set {args.set}") as run:
        t0 = time.time()
        dev = dev_stations()
        ctx = Context(F, dev, with_cqr=False)
        M = Models(F, ctx, dev)
        print(f"models + calibration ready {time.time()-t0:.0f}s; q_raw " +
              ", ".join(f"{v} {M.cal[v]['q_raw']:.4f}" for v in VARIANTS), flush=True)
        q0 = raw_quantiles(ctx, dev, M.alpha)[0]
        alpha, gint = M.alpha, F["intervals"]["aci_gamma_int"]
        parts = run.dir.parent / f"_parts_{frozen_hash()}"
        parts.mkdir(parents=True, exist_ok=True)
        if args.set == "original":
            t = station_table().reset_index(drop=True)
            SL = pd.DataFrame({"wban": t.wban, "role": t.role, "k": t.index})
        else:
            SL = station_list("fresh")[["wban", "role", "k"]]
        sampler = PeakSampler()
        for r in SL.itertuples():
            if (parts / f"{r.wban}.parquet").exists():
                print(f"{r.wban} cached", flush=True)
                continue
            try:
                waited = wait_for_ram(2.5, max_wait_s=float("inf"), log=lambda m: print(f"{r.wban}: {m}", flush=True))
            except MemoryPause as e:
                raise SystemExit(str(e))
            sampler.reset()
            ts = time.time()
            st = load_station(r.wban)
            rows = []
            for spec in segments(st, r.role):
                for seed in F["data"]["seeds"]["fault_test"]:
                    rng = np.random.default_rng([seed, int(r.k), spec.window, 3])      # identical to E3 / E3b
                    cand = np.zeros(len(st.y), bool)
                    cand[spec.lo:spec.hi] = spec.scored
                    win = place_windows(st.eligible, cand, LENGTHS, rng)
                    hid = np.zeros(len(st.y), bool)
                    blk = np.zeros(len(st.y), np.int16)
                    for a_, L in win:
                        hid[a_:a_ + L] = True
                        blk[a_:a_ + L] = L
                    seg = Segment(ctx, st.wban, st.df, np.where(hid, np.nan, st.y), spec.lo, spec.hi, gamma_int=gint)
                    lo, hi = spec.lo, spec.hi
                    m = hid[lo:hi] & spec.scored
                    if not m.any():
                        continue
                    pos = np.arange(lo, hi)
                    g_all = seg.gap
                    a_all = pos - g_all
                    yseg = seg.y[lo:hi]
                    upd = ~seg.alarm & np.isfinite(yseg) & (a_all >= 0)
                    t, g = pos[m], g_all[m]
                    wet = seg.wet[t]
                    row = pd.DataFrame({"wban": st.wban, "role": r.role, "window": spec.window, "seed": seed,
                                        "block": blk[t], "gap": g, "wet": wet, "y": st.y[t]})
                    for v in VARIANTS:
                        c = M.cal[v]
                        yh = M.predict(v, seg, t, t - g)
                        s = scale_at(c["scale"], g, wet)
                        z = np.full(hi - lo, np.nan)
                        tu = pos[upd]
                        pu = M.predict(v, seg, tu, a_all[upd], clip=False)
                        z[upd] = (st.y[tu] - pu) / scale_at(c["scale"], g_all[upd], seg.wet[tu])
                        q = aci_replay(seg, z, gint, c["scores"], alpha)
                        row[f"yhat_{v}"] = yh
                        row[f"hw_raw_{v}"] = q0 if v == "rf_nolag" else c["q_raw"]
                        row[f"hw_split_{v}"] = c["q_norm"] * s
                        row[f"hw_aci_{v}"] = q[m] * s
                        if v == "lgbm_delta":
                            assert np.allclose(yh, seg.yhat[m], equal_nan=True), "lgbm_delta prediction mismatch"
                            assert np.allclose(row["hw_aci_lgbm_delta"], seg.halfw[m], equal_nan=True), "ACI replay mismatch"
                    Xh = assemble(seg.st.F, seg.y, t, t - g, seg.med5, seg.iqr5)
                    wcp = WeightedCP(ctx.cal_X, ctx.cal_scores, alpha).fit_target(Xh[COVARIATES].to_numpy(float))
                    row["hw_wcp_lgbm_delta"] = wcp.q(Xh[COVARIATES].to_numpy(float)) * scale_at(ctx.scale, g, wet)
                    rows.append(row)
            pd.concat(rows, ignore_index=True).to_parquet(parts / f"{r.wban}.parquet")
            st = rows = seg = None
            gc.collect()
            pk, fr = sampler.peak_gb(), free_gb()
            runlog(f"{exp} station {r.wban}", time.time() - ts, "station done",
                   f"peak RSS {pk:.2f} GB; free RAM after {fr:.2f} GB; paused {waited:.0f} s before start")
            print(f"{r.wban} done {time.time()-ts:.0f}s (total {time.time()-t0:.0f}s) peak {pk:.2f} GB", flush=True)
        H = pd.concat([pd.read_parquet(parts / f"{w}.parquet") for w in SL.wban], ignore_index=True)
        H.to_parquet(run.dir / "hidden.parquet")
        summarize(H, run.dir, alpha, args.set)


def summarize(H, out, alpha, which):
    from scipy.stats import wilcoxon
    rec, gap, sta, itv, its = [], [], [], [], []
    for v in VARIANTS:
        e = H[f"yhat_{v}"] - H.y
        for keys, lst in ((["role"], rec), (["role", "block"], gap), (["role", "wban"], sta)):
            for k, d in H.assign(e=e).groupby(keys):
                k = k if isinstance(k, tuple) else (k,)
                lst.append({**dict(zip(keys, k)), "variant": v, "n": len(d), "rmse": float(np.sqrt(np.mean(d.e ** 2))),
                            "mae": float(d.e.abs().mean())})
        for meth in ("raw", "split", "aci") + (("wcp",) if v == "lgbm_delta" else ()):
            hw = H[f"hw_{meth}_{v}"]
            cov = (e.abs() <= hw)
            T = H[["role", "wban"]].assign(cov=cov, w=2 * hw.replace(np.inf, np.nan))
            S = T.groupby(["role", "wban"]).agg(coverage=("cov", "mean"), mean_width=("w", "mean")).reset_index()
            for _, s in S.iterrows():
                its.append({"role": s.role, "wban": s.wban, "variant": v, "interval": meth, "coverage": s.coverage,
                            "mean_width": s.mean_width})
            for role, d in T.groupby("role"):
                Sr = S[S.role == role]
                itv.append({"role": role, "variant": v, "interval": meth, "coverage": d["cov"].mean(),
                            "mean_width": d.w.mean(), "median_station_coverage": Sr.coverage.median(),
                            "worst_station_coverage": Sr.coverage.min(), "stations_below_0.85": int((Sr.coverage < 0.85).sum()),
                            "n_stations": len(Sr)})
    RO, RG, RS, IO, IS = (pd.DataFrame(x) for x in (rec, gap, sta, itv, its))
    sig4(RO).to_csv(out / "recon_overall.csv", index=False)
    sig4(RG).to_csv(out / "recon_by_gap.csv", index=False)
    sig4(RS.copy()).to_csv(out / "recon_by_station.csv", index=False)
    sig4(IO).to_csv(out / "intervals_overall.csv", index=False)
    sig4(IS.copy()).to_csv(out / "intervals_by_station.csv", index=False)
    pr = []
    for role, d in RS.groupby("role"):
        p = d.pivot(index="wban", columns="variant", values="rmse")
        for v in VARIANTS:
            if v == "lgbm_delta":
                continue
            x = (p.lgbm_delta - p[v]).dropna()
            pr.append({"role": role, "comparison": f"lgbm_delta - {v}", "n_stations": len(x), "median_diff": x.median(),
                       "lgbm_delta_better_stations": int((x < 0).sum()),
                       "p_wilcoxon": wilcoxon(x).pvalue if len(x) >= 5 and (x != 0).any() else np.nan})
    sig4(pd.DataFrame(pr)).to_csv(out / "paired_rmse.csv", index=False)
    an = []
    for step, v, meth in STEPS:
        for role, d in IS[(IS.variant == v) & (IS.interval == meth)].groupby("role"):
            o = IO[(IO.variant == v) & (IO.interval == meth) & (IO.role == role)].iloc[0]
            an.append({"role": role, "step": step, "variant": v, "interval": meth, "coverage": o.coverage,
                       "mean_width": o.mean_width, "median_station_coverage": d.coverage.median(),
                       "worst_station_coverage": d.coverage.min(), "stations_below_0.85": int((d.coverage < 0.85).sum())})
    A = pd.DataFrame(an)
    sig4(A).to_csv(out / "anatomy_steps.csv", index=False)
    print(RO.round(5).to_string())
    print(IO[IO.role != "dev"].round(4).to_string())
    print(A.round(4).to_string())
    if which == "original":
        fig(IS, alpha)


def fig(IS, alpha):
    import matplotlib.pyplot as plt
    from figs.style import FULL, OI, apply, savefig
    apply()
    fig, ax = plt.subplots(2, 1, figsize=(FULL, 2.9), sharex=True, gridspec_kw={"height_ratios": [1.6, 1.0]})
    rng = np.random.default_rng(0)
    for i, (step, v, meth) in enumerate(STEPS):
        S = IS[(IS.variant == v) & (IS.interval == meth)]
        for a, col in ((ax[0], "coverage"), (ax[1], "mean_width")):
            h = S[S.role == "heldout"][col].to_numpy()
            d = S[S.role == "dev"][col].to_numpy()
            a.boxplot(h, positions=[i], widths=0.45, showfliers=False, medianprops={"color": OI["vermillion"]},
                      boxprops={"color": "0.3"}, whiskerprops={"color": "0.3"}, capprops={"color": "0.3"})
            a.plot(i + rng.uniform(-0.12, 0.12, len(h)), h, "o", ms=2.2, color=OI["blue"], alpha=0.8,
                   label="held-out station" if i == 0 else None)
            a.plot(np.full(len(d), i + 0.32), d, "x", ms=3, color=OI["grey"], label="development station" if i == 0 else None)
    ax[0].axhline(1 - alpha, color="k", lw=0.6, ls="--")
    ax[0].set_ylabel("Station coverage", fontsize=7)
    ax[0].set_ylim(0, 1.02)
    ax[0].axvline(4.5, color="0.6", lw=0.5, ls=":")
    ax[1].axvline(4.5, color="0.6", lw=0.5, ls=":")
    ax[0].legend(loc="lower right", fontsize=6.5)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("Mean width\n(m$^3$ m$^{-3}$)", fontsize=7)
    ax[1].set_xticks(range(len(STEPS)), [STEP_LABEL[s] for s, _, _ in STEPS], fontsize=6.5)
    ax[0].text(2.0, 0.06, "raw split CP, identical features and anchors", ha="center", fontsize=6, style="italic")
    fig.tight_layout()
    savefig(fig, "e3b_anatomy_2x2")


if __name__ == "__main__":
    main()
