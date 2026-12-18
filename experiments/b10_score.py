"""B10 steps 4-5: frozen revision-2 pipeline on the fresh station set (and post hoc on the original held-out set).

Usage: python -m experiments.b10_score --set fresh|control|heldout_posthoc

  fresh            the 33 fresh stations (results/b10/latest/fresh_stations.csv minus Asheville 8 SSW)
  control          Asheville 8 SSW NC (53877), 9 km from the development station Asheville 13 S: same-site control
  heldout_posthoc  the original 20 held-out stations, hybrid-v3 "post hoc, not a clean test" (v3 was motivated by
                   their false-alarm diagnosis); same injection seeds as E4, so hybrid-v2 numbers reproduce E4

Requires config/frozen.yaml revision >= 2 with detectors.hybrid_v3 (hash checked). Same test windows, test seeds
{101, 202, 303, 404, 505} and test fault family as E3/E4. One station at a time, cached in
results/b10_<set>/_parts_<frozen hash>/.
Per station and window x seed:
  E3 (fresh, control): SM5 hidden in gap blocks (as E3); coverage and width of split CP, ACI, weighted CP and CQR with
     the frozen hybrid-v2 anchoring (exactly E3), plus ACI with hybrid-v3 anchoring (aci_v3).
  E4: test-family faults (as E4); detectors rules (conventional), Flagit-like, hybrid-v2, hybrid-v3; policies
     none, always-LOCF (v2 alarms), conventional risk-aware, gated (v2 alarms), gated (v3 alarms), oracle LGBM,
     oracle gated.
  E9: threshold trigger and FAO-56 decisions for the same series (unresolved hours -> last trusted value).
Outputs (results/b10_<set>/<ts>/): coverage_overall.csv, coverage_by_station.csv, detection_overall.csv,
detection_by_type.csv, detection_by_station.csv, repair_overall.csv, repair_by_station.csv, trigger.csv, bucket.csv,
trigger_by_station.csv, bucket_by_station.csv, paired_tests.csv (v3 vs v2 per station, Wilcoxon).
"""
from __future__ import annotations

import argparse
import gc
import pickle
import time

import numpy as np
import pandas as pd

from detectors.flagit_like import flagit_like_v3
from experiments.common import ROOT, Run, frozen_hash, require_frozen, runlog
from experiments.e4_faults import gate_params
from experiments.e_recon_dev import LENGTHS, sig4
from experiments.heldout import dev_stations, inject_sm5, load_station, segments, station_table
from experiments.memguard import MemoryPause, PeakSampler, free_gb, wait_for_ram
from experiments.pipeline import Context, Segment, detection_metrics, detector_alarms, finalize, policies
from faults.placement import place_windows
from features.build import assemble
from intervals.scale import scale_at
from intervals.split_cp import SplitCP
from intervals.weighted_cp import COVARIATES, WeightedCP
from irrigation import fao56_bucket as B
from irrigation import metrics as M
from irrigation import trigger as T
from irrigation.fallback import fill_unresolved
from policy import gate as G

CONTROL = "53877"
DETS = ("rules", "flagit_like", "hybrid_v2", "hybrid_v3")
E3M = ("split_cp", "aci", "weighted_cp", "cqr", "aci_v3")


def station_list(which: str) -> pd.DataFrame:
    if which == "heldout_posthoc":
        t = station_table().reset_index(drop=True)
        t["k"] = t.index                      # same k_station as E3/E4 -> identical injections
        return t[t.role == "heldout"][["wban", "station", "state", "lat", "texture", "k"]].assign(role="heldout")
    f = pd.read_csv(ROOT / "results/b10/latest/fresh_stations.csv", dtype={"wban": str}).reset_index(drop=True)
    f["k"] = 25 + f.index                     # fixed, distinct from the 25 original stations
    f = f[f.wban == CONTROL] if which == "control" else f[f.wban != CONTROL]
    return f[["wban", "station", "state", "lat", "texture", "k"]].assign(role=which)


def v3_flag(F, df_obs, y_obs):
    h3 = F["detectors"]["hybrid_v3"]
    rain6 = df_obs["P_CALC"].rolling(6, min_periods=1).sum().to_numpy()
    return flagit_like_v3(y_obs, rain6, h3["flagit_tau_rel"], h3["flagit_delta_abs"], int(h3["flagit_plateau_h"]))


def e3_station(ctx, F, st, role, ks, split, gint, alpha):
    rows = []
    for spec in segments(st, role):
        for seed in F["data"]["seeds"]["fault_test"]:
            rng = np.random.default_rng([seed, ks, spec.window, 3])
            cand = np.zeros(len(st.y), bool)
            cand[spec.lo:spec.hi] = spec.scored
            win = place_windows(st.eligible, cand, LENGTHS, rng)
            hid = np.zeros(len(st.y), bool)
            for a, L in win:
                hid[a:a + L] = True
            yobs = np.where(hid, np.nan, st.y)
            lo, hi = spec.lo, spec.hi
            m = hid[lo:hi] & spec.scored
            if not m.any():
                continue
            seg = Segment(ctx, st.wban, st.df, yobs, lo, hi, gamma_int=gint)
            seg3 = Segment(ctx, st.wban, st.df, yobs, lo, hi, gamma_int=gint, flag_override=v3_flag(F, st.df, yobs))
            t = np.arange(lo, hi)[m]
            g = seg.gap[m]
            s = scale_at(ctx.scale, g, seg.wet[t])
            y, yh = st.y[t], seg.yhat[m]
            Xh = assemble(seg.st.F, seg.y, t, t - g, seg.med5, seg.iqr5)
            wcp = WeightedCP(ctx.cal_X, ctx.cal_scores, alpha).fit_target(Xh[COVARIATES].to_numpy(float))
            clo, chi = ctx.cqr.interval(Xh, seg.y[t - g])
            row = pd.DataFrame({"wban": st.wban, "role": role, "window": spec.window, "seed": seed, "gap": g})
            for k_, (pred, hw) in {"split_cp": (yh, split.q * s), "aci": (yh, seg.halfw[m]),
                                   "weighted_cp": (yh, wcp.q(Xh[COVARIATES].to_numpy(float)) * s),
                                   "aci_v3": (seg3.yhat[m], seg3.halfw[m])}.items():
                row[f"cov_{k_}"] = np.abs(y - pred) <= hw
                row[f"w_{k_}"] = 2 * hw
            row["cov_cqr"] = (y >= clo) & (y <= chi)
            row["w_cqr"] = chi - clo
            rows.append(row)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def e4_station(ctx, F, st, role, ks, gate, riskaware, gint):
    det_rows, series = [], []
    types = None
    for spec in segments(st, role):
        for seed in F["data"]["seeds"]["fault_test"]:
            df_obs, y5, lab, recs, types = inject_sm5(st, spec, seed, ks)
            seg2 = Segment(ctx, st.wban, df_obs, y5, spec.lo, spec.hi, gamma_int=gint)
            seg3 = Segment(ctx, st.wban, df_obs, y5, spec.lo, spec.hi, gamma_int=gint,
                           flag_override=v3_flag(F, df_obs, y5))
            fault = lab > 0
            al = detector_alarms(seg2, ("rules", "flagit_like", "hybrid_v2"))
            al["hybrid_v3"] = seg3.alarm
            for d, a in al.items():
                det_rows.append({"wban": st.wban, "role": role, "window": spec.window, "seed": seed, "detector": d,
                                 "counts": detection_metrics(a, lab, spec.scored, types, recs, spec.lo)})
            P2 = policies(seg2, gate, riskaware, fault=fault)
            P3 = policies(seg3, gate, riskaware, fault=None)
            P = {"none": P2["none"], "always_locf": P2["always_locf"], "risk_aware": P2["risk_aware"],
                 "gated_v2": P2["gated_lgbm_aci"], "gated_v3": P3["gated_lgbm_aci"],
                 "oracle_lgbm": P2["oracle_lgbm"], "oracle_gated": P2["oracle_gated"]}
            ser = pd.DataFrame({"time": st.df.index[spec.lo:spec.hi], "truth": st.y[spec.lo:spec.hi].astype("float32"),
                                "obs": seg2.y[spec.lo:spec.hi].astype("float32"), "label": lab.astype("int8"),
                                "scored": spec.scored})
            for k, (o, s) in P.items():
                ser[k] = o.astype("float32")
                ser[f"st_{k}"] = s.astype("int8")
            series.append(ser.assign(wban=st.wban, role=role, window=spec.window, seed=seed))
    return det_rows, pd.concat(series, ignore_index=True), types


def e9_station(st, S, lat, tex):
    thr = T.threshold(st.df["SOIL_MOISTURE_5"].where(st.df.elig_sm5))
    tex = tex if isinstance(tex, str) and tex else B.DEFAULT
    pols = [c[3:] for c in S.columns if c.startswith("st_")]
    trig, buck = [], []
    for (win, seed), d in S.groupby(["window", "seed"]):
        idx = pd.DatetimeIndex(d.time)
        sc = d.scored.to_numpy()
        truth = d.truth.to_numpy(float)
        rain, tair = st.df.P_CALC.reindex(idx), st.df.T_HR_AVG.reindex(idx)
        bt = B.schedule(pd.Series(np.where(sc, truth, np.nan), index=idx), rain, tair, lat, tex)
        for p in pols:
            y = fill_unresolved(d[p].to_numpy(float), d[f"st_{p}"].to_numpy(), d.obs.to_numpy(float))
            base = {"wban": st.wban, "role": d.role.iloc[0], "window": win, "seed": seed, "policy": p}
            trig.append({**base, **M.trigger_metrics(truth, y, thr, idx, sc)})
            bp = B.schedule(pd.Series(np.where(sc, y, np.nan), index=idx), rain, tair, lat, tex)
            buck.append({**base, **M.bucket_metrics(bt, bp)})
    return trig, buck


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["fresh", "control", "heldout_posthoc"])
    args = ap.parse_args()
    F = require_frozen()
    if int(F.get("revision", 0)) < 2 or "hybrid_v3" not in F["detectors"]:
        raise SystemExit("frozen revision 2 with detectors.hybrid_v3 is required (re-freeze first)")
    exp = f"b10_{args.set}"
    with_e3 = args.set != "heldout_posthoc"
    with Run(exp, f"python -m experiments.b10_score --set {args.set}") as run:
        t0 = time.time()
        ctx = Context(F, dev_stations(), with_cqr=with_e3, with_learned_detectors=False)
        gate, riskaware = gate_params(F)
        gint, alpha = F["intervals"]["aci_gamma_int"], F["intervals"]["alpha"]
        split = SplitCP(ctx.cal_scores, alpha)
        parts = run.dir.parent / f"_parts_{frozen_hash()}"
        parts.mkdir(parents=True, exist_ok=True)
        sampler = PeakSampler()
        SL = station_list(args.set)
        for r in SL.itertuples():
            if (parts / f"{r.wban}.pkl").exists():
                print(f"{r.wban} cached", flush=True)
                continue
            try:
                waited = wait_for_ram(2.5, max_wait_s=float("inf"),     # pause between stations, never give up
                                      log=lambda m: print(f"{r.wban}: {m}", flush=True))
            except MemoryPause as e:
                runlog(f"{exp} station {r.wban}", 0, "paused-exit", str(e))
                raise SystemExit(f"stopping cleanly before {r.wban}: {e}")
            sampler.reset()
            ts = time.time()
            st = load_station(r.wban)
            E3 = e3_station(ctx, F, st, r.role, int(r.k), split, gint, alpha) if with_e3 else pd.DataFrame()
            det, S, types = e4_station(ctx, F, st, r.role, int(r.k), gate, riskaware, gint)
            trig, buck = e9_station(st, S, r.lat, r.texture)
            with open(parts / f"{r.wban}.pkl", "wb") as f:      # written last: marks the station complete
                pickle.dump({"e3": E3, "det": det, "types": types, "trig": trig, "buck": buck,
                             "rep": {p: (S[p].to_numpy(float), S[f"st_{p}"].to_numpy(), S.truth.to_numpy(float),
                                         S.label.to_numpy() > 0, S.scored.to_numpy())
                                     for p in [c[3:] for c in S.columns if c.startswith("st_")]}}, f)
            st = E3 = S = None
            gc.collect()
            pk, fr = sampler.peak_gb(), free_gb()
            runlog(f"{exp} station {r.wban}", time.time() - ts, "station done",
                   f"peak RSS {pk:.2f} GB; free RAM after {fr:.2f} GB; paused {waited:.0f} s before start")
            print(f"{r.wban} done {time.time()-ts:.0f}s (total {time.time()-t0:.0f}s) peak {pk:.2f} GB free {fr:.2f} GB",
                  flush=True)

        # ---------------- aggregate
        P = {}
        for w in SL.wban:
            with open(parts / f"{w}.pkl", "rb") as fh:
                P[w] = pickle.load(fh)
        types = next(iter(P.values()))["types"]
        role = SL.role.iloc[0]
        if with_e3:
            H = pd.concat([p["e3"] for p in P.values() if len(p["e3"])], ignore_index=True)

            def cov(df, keys):
                out = []
                for key, d in df.groupby(keys):
                    key = key if isinstance(key, tuple) else (key,)
                    for m_ in E3M:
                        out.append({**dict(zip(keys, key)), "method": m_, "n": len(d),
                                    "coverage": d[f"cov_{m_}"].astype(float).mean(),
                                    "mean_width": d[f"w_{m_}"].replace(np.inf, np.nan).mean()})
                return pd.DataFrame(out)
            CS = cov(H, ["role", "wban"])
            CO = cov(H, ["role"])
            CO["stations_below_0.85"] = [int((CS[CS.method == m_].coverage < 0.85).sum()) for m_ in CO.method]
            CO["worst_station_coverage"] = [CS[CS.method == m_].coverage.min() for m_ in CO.method]
            sig4(CO).to_csv(run.dir / "coverage_overall.csv", index=False)
            sig4(CS).to_csv(run.dir / "coverage_by_station.csv", index=False)
        Dt = pd.DataFrame([d for p in P.values() for d in p["det"]])

        def det_table(keys):
            out = []
            for key, d in Dt.groupby(keys):
                key = key if isinstance(key, tuple) else (key,)
                out.append({**dict(zip(keys, key)), **finalize(list(d.counts), types)})
            return pd.DataFrame(out)
        DS = det_table(["role", "wban", "detector"])
        DO = det_table(["role", "detector"])
        DO["stations_far_gt_5pct"] = [int((DS[DS.detector == d].far > 0.05).sum()) for d in DO.detector]
        DO["median_station_far"] = [DS[DS.detector == d].far.median() for d in DO.detector]
        cols = ["role", "detector", "far", "precision", "recall", "f1", "macro_f1", "stations_far_gt_5pct",
                "median_station_far", "fp", "clean_hours"]
        sig4(DO[cols].copy()).to_csv(run.dir / "detection_overall.csv", index=False)
        sig4(DS[["role", "wban", "detector", "far", "precision", "recall", "f1", "macro_f1"]].copy()).to_csv(
            run.dir / "detection_by_station.csv", index=False)
        bt = [{"role": r.role, "detector": r.detector, "type": t, "f1": getattr(r, f"f1_{t}"),
               "recall": getattr(r, f"recall_{t}"), "delay_median_h": getattr(r, f"delay_median_{t}")}
              for r in DO.itertuples() for t in types]
        sig4(pd.DataFrame(bt)).to_csv(run.dir / "detection_by_type.csv", index=False)
        pols = list(next(iter(P.values()))["rep"].keys())
        rs = [{"role": role, "wban": w, "policy": k, **G.repair_metrics(*p["rep"][k])} for w, p in P.items() for k in pols]
        RS = pd.DataFrame(rs)
        sig4(RS.copy()).to_csv(run.dir / "repair_by_station.csv", index=False)
        ro = [{"role": role, "policy": k, **G.repair_metrics(*(np.concatenate([p["rep"][k][i] for p in P.values()])
                                                                 for i in range(5)))} for k in pols]
        RO = pd.DataFrame(ro)
        sig4(RO.copy()).to_csv(run.dir / "repair_overall.csv", index=False)
        Tg = pd.DataFrame([x for p in P.values() for x in p["trig"]])
        Bk = pd.DataFrame([x for p in P.values() for x in p["buck"]])

        def agg(df, keys):
            g = df.groupby(keys)
            num = [c for c in df.columns if c not in keys + ["window", "seed", "wban", "role", "policy",
                                                             "decision_accuracy"] and df[c].dtype != object]
            out = g[num].sum()
            out["decision_accuracy"] = g["decision_accuracy"].mean()
            return out.reset_index()
        sig4(agg(Tg, ["role", "policy"])).to_csv(run.dir / "trigger.csv", index=False)
        sig4(agg(Bk, ["role", "policy"])).to_csv(run.dir / "bucket.csv", index=False)
        sig4(agg(Tg, ["role", "wban", "policy"])).to_csv(run.dir / "trigger_by_station.csv", index=False)
        sig4(agg(Bk, ["role", "wban", "policy"])).to_csv(run.dir / "bucket_by_station.csv", index=False)

        # paired per-station tests, v3 vs v2 (two-sided Wilcoxon) + gated v2/v3 vs baselines
        from scipy.stats import wilcoxon
        tests = []

        def paired(fam, metric, a, b, better):
            x, y = a.to_numpy(float), b.to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            d = x - y
            p = wilcoxon(x, y).pvalue if np.any(d != 0) else 1.0
            nb = int((d < 0).sum() if better == "lower" else (d > 0).sum())
            tests.append({"family": fam, "metric": metric, "n_stations": int(ok.sum()), "median_diff": float(np.median(d)),
                          "first_better_stations": nb, "p": float(p)})
        piv = DS.pivot(index="wban", columns="detector", values="far")
        pm = DS.pivot(index="wban", columns="detector", values="macro_f1")
        paired("detection v3 vs v2", "far", piv.hybrid_v3, piv.hybrid_v2, "lower")
        paired("detection v3 vs v2", "macro_f1", pm.hybrid_v3, pm.hybrid_v2, "higher")
        paired("detection v3 vs flagit_like", "macro_f1", pm.hybrid_v3, pm.flagit_like, "higher")
        paired("detection v3 vs rules", "macro_f1", pm.hybrid_v3, pm.rules, "higher")
        rp = RS.pivot(index="wban", columns="policy", values="rmse_fault")
        for b in ("gated_v2", "always_locf", "risk_aware", "none"):
            paired(f"repair gated_v3 vs {b}", "rmse_fault", rp.gated_v3, rp[b], "lower")
        paired("repair gated_v2 vs always_locf", "rmse_fault", rp.gated_v2, rp.always_locf, "lower")
        ta = agg(Tg, ["wban", "policy"]).pivot(index="wban", columns="policy", values="false_events")
        paired("irrigation gated_v3 vs none", "trigger false_events", ta.gated_v3, ta.none, "lower")
        paired("irrigation gated_v3 vs gated_v2", "trigger false_events", ta.gated_v3, ta.gated_v2, "lower")
        sig4(pd.DataFrame(tests)).to_csv(run.dir / "paired_tests.csv", index=False)

        print(DO[cols].round(4).to_string())
        print(RO[["policy", "rmse_all", "rmse_fault", "unresolved_fault", "review_burden_normal"]].round(5).to_string())
        print(agg(Tg, ["role", "policy"])[["policy", "false_events", "missed_events", "decision_accuracy"]].to_string())
        if with_e3:
            print(CO.round(4).to_string())
        print(pd.DataFrame(tests).round(4).to_string())
        run.note = "; ".join(f"{r.detector} FAR {r.far:.4f} macroF1 {r.macro_f1:.4f} >5%: {r.stations_far_gt_5pct}"
                             for r in DO.itertuples())


if __name__ == "__main__":
    main()
