"""B3 iteration 2: hybrid-v2 detector on the development stations (tune 2022, tuning fault family).

Usage: python -m experiments.e_detect_dev_v2

Changes from hybrid-v1 (results/e_detect_dev, kept as "hybrid-v1 (failed)"):
  1. plausibility rules = Flagit-like (relative jump with no rain, plateau >= 24 h, missing/range)
     instead of the conventional rules (constant run >= 9 h);
  2. rain-aware residual thresholds: CUSUM h and ACI-exceedance run m separately for wet hours
     (rain > 0.2 mm in the last 6 h) and dry hours;
  3. drift component: two-sided CUSUM on the standardized deviation of (SM5 - SM10) from its
     causal trailing 7-day median (detectors/drift.py), MAD from development calibrate data.
Selection: maximize macro-F1 on tune seeds {11, 23} subject to FAR <= 5% at EVERY development
station. Grid in two stages (A: thresholds without drift; B: drift settings on the 5 best
feasible stage-A configurations). Report on seeds {37, 41, 53}: pooled, per station, per type.
Decision rule (fixed in advance): hybrid-v2 passes if FAR <= 5% at every development station on the
report seeds AND (macro-F1 > Flagit-like OR drift recall > Flagit-like). Written to decision.json.
This script never writes config/frozen.yaml.
"""
from __future__ import annotations

import json
import time
from itertools import product

import numpy as np
import pandas as pd

from detectors.crossdepth import crossdepth
from detectors.drift import deviation, mad_scale
from detectors.flagit_like import flagit_like
from detectors.hybrid import AnchoredPredictor, HybridConfig, run_online
from experiments import e_detect_dev as D
from experiments.common import ROOT, Run
from experiments.e_recon_dev import load_dev, sig4
from features.build import sm5_norm_stats
from intervals.scale import calibration_residuals, fit_scale, scale_at
from models import reconstructors as R

FAR_MAX = D.FAR_MAX
TYPES = D.TYPES


class CaseV2(D.Case):
    def __init__(self, st, seed, k, model, scale, tau_jump, plateau_h, mad):
        super().__init__(st, seed, k, model, scale)
        self.flag = flagit_like(self.yobs, self.rain6, tau_jump, plateau_h)
        hist = np.where(self.flag, np.nan, self.yobs)
        med5, iqr5 = sm5_norm_stats(pd.Series(hist, index=st.df.index))
        self.pred = AnchoredPredictor(model, st, self.yobs, med5, iqr5)
        self.p1 = self.pred.one_step(self.lo, self.hi)
        self.dz = deviation(self.yobs, self.sm10, self.flag) / mad


def station_metrics(cases, alarms) -> pd.DataFrame:
    rows = []
    for w in sorted({c.st.wban for c in cases}):
        idx = [i for i, c in enumerate(cases) if c.st.wban == w]
        m = D.metrics([cases[i] for i in idx], [alarms[i] for i in idx])
        rows.append({"wban": w, **m})
    return pd.DataFrame(rows)


def evaluate(name, params, cases, fn):
    al = [fn(c) for c in cases]
    pooled = D.metrics(cases, al)
    per = station_metrics(cases, al)
    out = {"detector": name, **params, **pooled, "max_station_far": float(per.far.max())}
    for r in per.itertuples():
        out[f"far_{r.wban}"] = r.far
    return out, per


def online(cfg, cross_thr, scale, cal):
    def fn(c):
        cross = crossdepth(c.yobs, c.sm10, c.rain6, cross_thr, np.inf) if cfg.use_cross else np.zeros(len(c.yobs), bool)
        return run_online(c.pred, c.p1, c.lo, c.hi, scale, cal, cfg, c.flag, cross, c.a0, c.wet, c.dz)["alarm"]
    return fn


def pick(G: pd.DataFrame) -> pd.Series:
    ok = G[G.max_station_far <= FAR_MAX]
    return ok.loc[ok.macro_f1.idxmax()] if len(ok) else G.loc[G.max_station_far.idxmin()]


def main() -> None:
    with Run("e_detect_dev_v2", "python -m experiments.e_detect_dev_v2") as run:
        t0 = time.time()
        v1 = json.loads((ROOT / "results/e_detect_dev/latest/selected.json").read_text())
        b2 = json.loads((ROOT / "results/e_recon_dev/latest/selected.json").read_text())
        tau, plat = v1["flagit_like"]["tau_jump"], 24
        st = load_dev()
        model = R.LGBMDelta(**b2["lgbm_delta"], name="lgbm_delta").fit(st)
        res = calibration_residuals(model, st)
        scale = fit_scale(res)
        cal = (res.r.abs() / scale_at(scale, res.g, res.wet)).to_numpy()
        cal_dev = [deviation(x.y, x.F["sm10"].to_numpy())[(x.split == "calibrate") & x.eligible] for x in st]
        mad = mad_scale(cal_dev)
        cases = {(s, x.wban): CaseV2(x, s, k, model, scale, tau, plat, mad)
                 for s in D.CFG["seeds"]["fault_tune"] for k, x in enumerate(st)}
        sel = [c for (s, _), c in cases.items() if s in D.SELECT_SEEDS]
        rep = [c for (s, _), c in cases.items() if s in D.REPORT_SEEDS]
        print(f"cases ready {time.time()-t0:.0f}s; MAD {mad:.5f}", flush=True)
        rt = [{"step": "model+cases", "s": round(time.time() - t0, 1)}]
        k_cusum = v1["cusum"]["k"]
        grid = []

        # drift CUSUM alone (diagnostic detector)
        t1 = time.time()
        for kd, hd, hold in product([1.0, 2.0, 3.0, 4.0], [10, 20, 40, 80], [True, False]):
            cfg = HybridConfig(use_rules=False, use_cusum=False, use_cross=False, use_aci=False,
                               use_drift=True, kd=kd, hd=hd, drift_wet_hold=hold, t_reset=v1["hybrid"]["t_reset"])
            grid.append({"stage": "drift_only", **evaluate("drift_cusum", {"kd": kd, "hd": hd, "hold": hold},
                                                         sel, online(cfg, 0, scale, cal))[0]})
        rt.append({"step": "grid drift_cusum", "s": round(time.time() - t1, 1)})

        # stage A: rain-aware thresholds, no drift
        t1 = time.time()
        hpairs = [(hd_, hw) for hd_ in (40, 80, 120) for hw in (80, 160, np.inf) if hw >= hd_]
        mpairs = [(md_, mw) for md_ in (6, 8, 12) for mw in (12, 24, np.inf)]
        for (h_, hw), (m_, mw), g_, ct in product(hpairs, mpairs, [0.005, 0.05], [0.02, 0.03]):
            cfg = HybridConfig(k=k_cusum, h=h_, h_wet=hw, m=m_, m_wet=mw, gamma=g_, alpha=D.ALPHA,
                               t_reset=v1["hybrid"]["t_reset"])
            p = {"h": h_, "h_wet": hw, "m": m_, "m_wet": mw, "gamma": g_, "cross_thr1": ct, "use_drift": False}
            grid.append({"stage": "A", **evaluate("hybrid_v2", p, sel, online(cfg, ct, scale, cal))[0]})
        rt.append({"step": "grid hybrid_v2 stage A", "s": round(time.time() - t1, 1)})
        A = pd.DataFrame([g for g in grid if g["stage"] == "A"])
        feas = A[A.max_station_far <= FAR_MAX].sort_values("macro_f1", ascending=False)
        top = (feas if len(feas) else A.sort_values("max_station_far")).head(5)
        print(f"stage A {time.time()-t1:.0f}s: {len(feas)}/{len(A)} feasible; best macroF1 "
              f"{feas.macro_f1.max() if len(feas) else float('nan'):.3f}", flush=True)

        # stage B: add the drift component to the 5 best stage-A settings
        t1 = time.time()
        for r, (kd, hd, hold) in product(top.itertuples(), product([1.0, 2.0, 3.0, 4.0], [10, 20, 40, 80], [True, False])):
            cfg = HybridConfig(k=k_cusum, h=r.h, h_wet=r.h_wet, m=int(r.m), m_wet=r.m_wet, gamma=r.gamma,
                               alpha=D.ALPHA, t_reset=v1["hybrid"]["t_reset"], use_drift=True, kd=kd, hd=hd,
                               drift_wet_hold=hold)
            p = {"h": r.h, "h_wet": r.h_wet, "m": r.m, "m_wet": r.m_wet, "gamma": r.gamma, "cross_thr1": r.cross_thr1,
                 "use_drift": True, "kd": kd, "hd": hd, "hold": hold}
            grid.append({"stage": "B", **evaluate("hybrid_v2", p, sel, online(cfg, r.cross_thr1, scale, cal))[0]})
        rt.append({"step": "grid hybrid_v2 stage B", "s": round(time.time() - t1, 1)})
        G = pd.DataFrame(grid)
        sig4(G.copy()).to_csv(run.dir / "grid.csv", index=False)

        bh = pick(G[G.detector == "hybrid_v2"])
        bd = pick(G[G.detector == "drift_cusum"])

        def cfg_of(b, drift_only=False):
            if drift_only:
                return HybridConfig(use_rules=False, use_cusum=False, use_cross=False, use_aci=False, use_drift=True,
                                    kd=float(b.kd), hd=float(b.hd), drift_wet_hold=bool(b.hold),
                                    t_reset=v1["hybrid"]["t_reset"])
            ud = bool(b.use_drift)
            return HybridConfig(k=k_cusum, h=float(b.h), h_wet=float(b.h_wet), m=int(b.m), m_wet=float(b.m_wet),
                                gamma=float(b.gamma), alpha=D.ALPHA, t_reset=v1["hybrid"]["t_reset"], use_drift=ud,
                                kd=float(b.kd) if ud else 1.0, hd=float(b.hd) if ud else 20.0,
                                drift_wet_hold=bool(b.hold) if ud else True)

        def jnum(v):
            if isinstance(v, (bool, np.bool_)):
                return bool(v)
            v = float(v)
            return None if np.isinf(v) else (int(v) if v.is_integer() else v)

        hv2 = {"flagit_tau_jump": tau, "flagit_plateau_h": plat, "cross_thr1": jnum(bh.cross_thr1),
               "k": k_cusum, "h_dry": jnum(bh.h), "h_wet": jnum(bh.h_wet), "m_dry": jnum(bh.m), "m_wet": jnum(bh.m_wet),
               "gamma": jnum(bh.gamma), "alpha": D.ALPHA, "t_reset": v1["hybrid"]["t_reset"],
               "use_drift": bool(bh.use_drift), "kd": jnum(bh.kd) if bh.use_drift else None,
               "hd": jnum(bh.hd) if bh.use_drift else None, "drift_wet_hold": bool(bh.hold) if bh.use_drift else None,
               "drift_mad": mad, "_feasible_on_tune": bool(bh.max_station_far <= FAR_MAX)}
        selected = {"note": "B3 iteration 2, selected on tune seeds 11, 23 with FAR <= 5% at every development "
                            "station. Not frozen.", "hybrid_v2": hv2,
                    "drift_cusum": {"kd": jnum(bd.kd), "hd": jnum(bd.hd), "drift_wet_hold": bool(bd.hold),
                                    "_feasible_on_tune": bool(bd.max_station_far <= FAR_MAX)}}
        (run.dir / "selected.json").write_text(json.dumps(selected, indent=1))
        print("selected", json.dumps(selected), flush=True)

        # ---- report seeds: v2 vs the v1 detectors that matter for the decision
        h1 = v1["hybrid"]
        rep_specs = {
            "rules": lambda c: c.rules[c.lo:c.hi],
            "flagit_like": lambda c: c.flag[c.lo:c.hi],
            "hybrid_v1": lambda c: run_online(
                c.pred, c.p1, c.lo, c.hi, scale, cal,
                HybridConfig(k=h1["k"], h=h1["h"], m=h1["m"], gamma=h1["gamma"], alpha=h1["alpha"], t_reset=h1["t_reset"]),
                c.rules, crossdepth(c.yobs, c.sm10, c.rain6, h1["thr1"], np.inf), c.a0, c.wet)["alarm"],
            "drift_cusum": online(cfg_of(bd, True), 0, scale, cal),
            "hybrid_v2": online(cfg_of(bh), float(bh.cross_thr1), scale, cal),
        }
        overall, perst, bytype = [], [], []
        for name, fn in rep_specs.items():
            o, per = evaluate(name, {}, rep, fn)
            overall.append(o)
            perst.append(per.assign(detector=name))
            for t in TYPES:
                bytype.append({"detector": name, "type": t, "f1": o[f"f1_{t}"], "recall": o[f"recall_{t}"],
                               "windows_detected": o[f"windows_detected_{t}"],
                               "delay_median_h": o[f"delay_median_{t}"]})
        O = pd.DataFrame(overall)
        cols = ["detector", "far", "max_station_far", "precision", "recall", "f1", "macro_f1", "fp", "clean_hours"]
        sig4(O[cols].copy()).to_csv(run.dir / "report_overall.csv", index=False)
        P = pd.concat(perst)
        pc = ["detector", "wban", "far", "precision", "recall", "f1", "macro_f1"] + [f"recall_{t}" for t in TYPES]
        sig4(P[pc].copy()).to_csv(run.dir / "report_by_station.csv", index=False)
        BT = pd.DataFrame(bytype)
        sig4(BT.copy()).to_csv(run.dir / "report_by_type.csv", index=False)
        pd.DataFrame(rt).to_csv(run.dir / "runtime.csv", index=False)

        v2 = O.set_index("detector").loc["hybrid_v2"]
        fl = O.set_index("detector").loc["flagit_like"]
        dec = {"far_every_station_ok": bool(v2.max_station_far <= FAR_MAX),
               "max_station_far": float(v2.max_station_far),
               "macro_f1_v2": float(v2.macro_f1), "macro_f1_flagit": float(fl.macro_f1),
               "drift_recall_v2": float(v2.recall_drift), "drift_recall_flagit": float(fl.recall_drift),
               "beats_flagit_macro_f1": bool(v2.macro_f1 > fl.macro_f1),
               "beats_flagit_drift_recall": bool(v2.recall_drift > fl.recall_drift)}
        dec["pass"] = dec["far_every_station_ok"] and (dec["beats_flagit_macro_f1"] or dec["beats_flagit_drift_recall"])
        (run.dir / "decision.json").write_text(json.dumps(dec, indent=1))
        D.fig(BT.replace({"detector": {"hybrid_v2": "hybrid"}}).query("detector != 'hybrid_v1'"),
              "e_detect_dev_v2_f1_by_type")
        run.note = f"decision pass={dec['pass']}; " + "; ".join(
            f"{r.detector} FAR {r.far:.3f} maxFAR {r.max_station_far:.3f} macroF1 {r.macro_f1:.3f}" for r in O.itertuples())
        print(O[cols].round(4).to_string())
        print(P.pivot(index="wban", columns="detector", values="far").round(4).to_string())
        print(BT.pivot(index="detector", columns="type", values="recall").round(3).to_string())
        print(json.dumps(dec, indent=1))


if __name__ == "__main__":
    main()
