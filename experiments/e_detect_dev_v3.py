"""B10 step 2: hybrid-v3 on the development stations only (tune 2022, tuning fault family).

Usage: python -m experiments.e_detect_dev_v3

hybrid-v3 = hybrid-v2 (frozen r1, config/frozen.yaml detectors.hybrid) with ONLY the Flagit-like plausibility
rules changed:
  (a) jump test with an absolute floor: |dSM5| > max(tau_rel * SM5_{t-1}, delta_abs), tau_rel = 0.1 (frozen),
      delta_abs in {0.003, 0.005, 0.01};
  (b) constant-run (plateau) length in {9, 12, 18, 24} h, only when no rain in 6 h.
CUSUM, cross-depth, ACI exceedance, t_reset, reconstructor, scale and calibration are the frozen r1 values.
The rule flags also decide re-anchoring and the normalisation history, so the predictor is rebuilt per setting.
Selection: maximize macro-F1 on tune seeds {11, 23} subject to FAR <= 5% at EVERY development station (same rule
as v2). Report on seeds {37, 41, 53}: hybrid-v2 (= delta_abs 0.001, plateau 24 in this code, as a check),
hybrid-v3, conventional rules, Flagit-like. Nothing from held-out or fresh stations is read.
This script never writes config/frozen.yaml.
"""
from __future__ import annotations

import json
import time
from itertools import product

import numpy as np
import pandas as pd

from detectors.crossdepth import crossdepth
from detectors.drift import deviation
from detectors.flagit_like import flagit_like_v3
from detectors.hybrid import AnchoredPredictor
from experiments import e_detect_dev as D
from experiments.common import ROOT, Run, require_frozen
from experiments.e_detect_dev_v2 import evaluate, pick
from experiments.e_recon_dev import load_dev, sig4
from experiments.pipeline import hybrid_cfg
from features.build import sm5_norm_stats
from intervals.scale import calibration_residuals, fit_scale, scale_at
from models import reconstructors as R

DELTAS = [0.003, 0.005, 0.01]
PLATEAUS = [9, 12, 18, 24]
TAU_REL = 0.1


class CaseV3(D.Case):
    """Tuning-family case; flags and predictor are rebuilt for each (delta_abs, plateau_h) by set_rules()."""

    def __init__(self, st, seed, k, model, scale, mad):
        super().__init__(st, seed, k, model, scale)
        self.model, self.mad = model, mad

    def set_rules(self, delta_abs, plateau_h):
        st = self.st
        self.flag = flagit_like_v3(self.yobs, self.rain6, TAU_REL, delta_abs, plateau_h)
        hist = np.where(self.flag, np.nan, self.yobs)
        med5, iqr5 = sm5_norm_stats(pd.Series(hist, index=st.df.index))
        self.pred = AnchoredPredictor(self.model, st, self.yobs, med5, iqr5)
        self.p1 = self.pred.one_step(self.lo, self.hi)
        self.dz = deviation(self.yobs, self.sm10, self.flag) / self.mad
        return self


def online(cfg, cross_thr, scale, cal):
    from detectors.hybrid import run_online

    def fn(c):
        cross = crossdepth(c.yobs, c.sm10, c.rain6, cross_thr, np.inf)
        return run_online(c.pred, c.p1, c.lo, c.hi, scale, cal, cfg, c.flag, cross, c.a0, c.wet, c.dz)["alarm"]
    return fn


def main() -> None:
    F = require_frozen()           # frozen r1: everything except the rule settings comes from here
    h2 = F["detectors"]["hybrid"]
    assert not h2["use_drift"]
    with Run("e_detect_dev_v3", "python -m experiments.e_detect_dev_v3") as run:
        t0 = time.time()
        st = load_dev()
        model = R.LGBMDelta(**F["reconstructors"]["lgbm_delta"], name="lgbm_delta").fit(st)
        res = calibration_residuals(model, st)
        scale = fit_scale(res)
        cal = (res.r.abs() / scale_at(scale, res.g, res.wet)).to_numpy()
        mad = h2["drift_mad"]
        cfg = hybrid_cfg(h2)
        ct = h2["cross_thr1"]
        cases = {(s, x.wban): CaseV3(x, s, k, model, scale, mad)
                 for s in D.CFG["seeds"]["fault_tune"] for k, x in enumerate(st)}
        sel = [c for (s, _), c in cases.items() if s in D.SELECT_SEEDS]
        rep = [c for (s, _), c in cases.items() if s in D.REPORT_SEEDS]
        print(f"cases ready {time.time()-t0:.0f}s", flush=True)
        grid = []
        for da, ph in product(DELTAS, PLATEAUS):
            t1 = time.time()
            for c in sel:
                c.set_rules(da, ph)
            row, _ = evaluate("hybrid_v3", {"delta_abs": da, "plateau_h": ph}, sel, online(cfg, ct, scale, cal))
            grid.append(row)
            print(f"delta {da} plateau {ph}: macroF1 {row['macro_f1']:.4f} FAR {row['far']:.4f} "
                  f"maxFAR {row['max_station_far']:.4f} ({time.time()-t1:.0f}s)", flush=True)
        G = pd.DataFrame(grid)
        sig4(G.copy()).to_csv(run.dir / "grid.csv", index=False)
        b = pick(G)
        sel_json = {"note": "B10: hybrid-v3 selected on development tune seeds 11, 23 (FAR <= 5% at every "
                            "development station, then max macro-F1). Only the Flagit-like rules differ from "
                            "hybrid-v2 (frozen r1). Not frozen by this script.",
                    "hybrid_v3": {"flagit_tau_rel": TAU_REL, "flagit_delta_abs": float(b.delta_abs),
                                  "flagit_plateau_h": int(b.plateau_h),
                                  "_feasible_on_tune": bool(b.max_station_far <= D.FAR_MAX),
                                  "_tune_macro_f1": float(b.macro_f1), "_tune_max_station_far": float(b.max_station_far)}}
        (run.dir / "selected.json").write_text(json.dumps(sel_json, indent=1))
        print("selected", json.dumps(sel_json), flush=True)

        # report seeds
        specs = {"hybrid_v2": (0.001, int(h2["flagit_plateau_h"])), "hybrid_v3": (float(b.delta_abs), int(b.plateau_h))}
        overall, perst, bytype = [], [], []
        for name, (da, ph) in specs.items():
            for c in rep:
                c.set_rules(da, ph)
            o, per = evaluate(name, {}, rep, online(cfg, ct, scale, cal))
            overall.append(o)
            perst.append(per.assign(detector=name))
        for name, fn in {"rules": lambda c: c.rules[c.lo:c.hi],
                         "flagit_like": lambda c: flagit_like_v3(c.yobs, c.rain6, TAU_REL, 0.001,
                                                                 int(h2["flagit_plateau_h"]))[c.lo:c.hi]}.items():
            o, per = evaluate(name, {}, rep, fn)
            overall.append(o)
            perst.append(per.assign(detector=name))
        for o in overall:
            for t in D.TYPES:
                bytype.append({"detector": o["detector"], "type": t, "f1": o[f"f1_{t}"], "recall": o[f"recall_{t}"],
                               "delay_median_h": o[f"delay_median_{t}"]})
        O = pd.DataFrame(overall)
        cols = ["detector", "far", "max_station_far", "precision", "recall", "f1", "macro_f1", "fp", "clean_hours"]
        sig4(O[cols].copy()).to_csv(run.dir / "report_overall.csv", index=False)
        P = pd.concat(perst)
        sig4(P[["detector", "wban", "far", "precision", "recall", "f1", "macro_f1"]].copy()).to_csv(
            run.dir / "report_by_station.csv", index=False)
        sig4(pd.DataFrame(bytype)).to_csv(run.dir / "report_by_type.csv", index=False)
        run.note = (f"selected delta_abs {b.delta_abs} plateau {int(b.plateau_h)} (tune macroF1 {b.macro_f1:.3f}, "
                    f"maxFAR {b.max_station_far:.3f}); report: " +
                    "; ".join(f"{r.detector} FAR {r.far:.4f} maxFAR {r.max_station_far:.4f} macroF1 {r.macro_f1:.4f}"
                              for r in O.itertuples()))
        print(O[cols].round(4).to_string())
        print(P.pivot(index="wban", columns="detector", values="far").round(4).to_string())


if __name__ == "__main__":
    main()
