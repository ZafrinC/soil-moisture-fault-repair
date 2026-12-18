"""B3: detectors on the development stations (tune year 2022, tuning fault family).

Usage: python -m experiments.e_detect_dev [--low-priority]

Protocol
  * lgbm_delta (B2-selected hyperparameters) fitted on train of the 5 development stations.
  * Residual scale s(g) and normalized calibration scores from the development CALIBRATE split.
  * In the tune split of each development station, faults from faults/train_family.py are
    injected in non-overlapping 12 h windows covering ~10% of eligible hours (one type per
    window, drawn uniformly), placement seeds = tuning seeds.
  * Threshold selection: maximize macro-F1 over fault types subject to false-alarm rate
    <= 5% on uncorrupted hours, on seeds {11, 23}. Report on seeds {37, 41, 53}.
    F1 of type k is computed on (type-k fault hours) + (all clean hours); macro = mean over types.
  * Scored hours: tune split, truth eligible.
Outputs (results/e_detect_dev/<ts>/): masks.parquet, grid.csv, selected.json (NOT frozen.yaml),
  report_overall.csv, report_by_type.csv, delay_by_type.csv, scale.csv, runtime.csv,
  figs/e_detect_dev_f1_by_type.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import product

if "--low-priority" in sys.argv:
    from experiments.common import low_priority
    low_priority(2)

import numpy as np
import pandas as pd
import yaml

from detectors.crossdepth import crossdepth
from detectors.flagit_like import flagit_like
from detectors.hybrid import AnchoredPredictor, HybridConfig, run_online
from detectors.iforest import IForestDetector, window_features
from detectors.lstm_ae import LSTMAE, SEQ, seq_features, windows
from detectors.rules import rules
from experiments.common import ROOT, Run
from experiments.e_recon_dev import load_dev, sig4
from faults import train_family as TF
from faults.placement import place_windows
from features.build import sm5_norm_stats
from intervals.scale import calibration_residuals, fit_scale, scale_at, wet_mask
from models import reconstructors as R

CFG = yaml.safe_load((ROOT / "config/base.yaml").read_text())
SELECT_SEEDS = [11, 23]
REPORT_SEEDS = [37, 41, 53]
FAR_MAX = 0.05
ALPHA = 0.10
TYPES = list(TF.TYPES)


# ------------------------------------------------------------------ data per (seed, station)
class Case:
    def __init__(self, st, seed, k, model, scale):
        self.st, self.seed = st, seed
        rng = np.random.default_rng([seed, k, 7])
        self.win = place_windows(st.eligible, st.split == "tune", [TF.DEFAULT_LEN], rng)
        self.yobs, self.lab, self.recs = TF.inject(st.y, self.win, rng)
        idx = np.flatnonzero(st.split == "tune")
        self.lo, self.hi = idx.min(), idx.max() + 1
        self.score_mask = (st.split == "tune") & st.eligible
        F = st.F
        self.sm10 = F["sm10"].to_numpy()
        self.rain6 = F["rain_6h"].to_numpy()
        self.rain1 = F["rain_1h"].to_numpy()
        self.wet = wet_mask(F)
        self.rules = rules(self.yobs)
        clean_hist = np.where(self.rules, np.nan, self.yobs)
        med5, iqr5 = sm5_norm_stats(pd.Series(clean_hist, index=st.df.index))
        self.pred = AnchoredPredictor(model, st, self.yobs, med5, iqr5)
        self.p1 = self.pred.one_step(self.lo, self.hi)
        prior = np.flatnonzero(st.trusted0[:self.lo])
        self.a0 = int(prior[-1]) if len(prior) else -1


def metrics(cases, alarms) -> dict:
    """alarms: list of bool arrays over [lo, hi) aligned with cases."""
    tp = {t: 0 for t in TYPES}
    fn = {t: 0 for t in TYPES}
    fp = clean = 0
    delays = {t: [] for t in TYPES}
    det = {t: [0, 0] for t in TYPES}
    for c, al in zip(cases, alarms):
        full = np.zeros(len(c.yobs), dtype=bool)
        full[c.lo:c.hi] = al
        m = c.score_mask
        lab = c.lab
        fp += int((full & m & (lab == 0)).sum())
        clean += int((m & (lab == 0)).sum())
        for k, t in enumerate(TYPES, 1):
            sel = m & (lab == k)
            tp[t] += int((full & sel).sum())
            fn[t] += int((~full & sel).sum())
        for r in c.recs:
            s, L, t = r["start"], r["length"], r["type"]
            hit = np.flatnonzero(full[s:s + L])
            det[t][1] += 1
            if len(hit):
                det[t][0] += 1
                delays[t].append(int(hit[0]))
    far = fp / max(clean, 1)
    out = {"far": far, "fp": fp, "clean_hours": clean}
    f1s = []
    for t in TYPES:
        f1 = 2 * tp[t] / max(2 * tp[t] + fp + fn[t], 1)
        f1s.append(f1)
        out[f"f1_{t}"] = f1
        out[f"recall_{t}"] = tp[t] / max(tp[t] + fn[t], 1)
        out[f"windows_detected_{t}"] = det[t][0] / max(det[t][1], 1)
        out[f"delay_median_{t}"] = float(np.median(delays[t])) if delays[t] else np.nan
    TP, FN = sum(tp.values()), sum(fn.values())
    out["macro_f1"] = float(np.mean(f1s))
    out["precision"] = TP / max(TP + fp, 1)
    out["recall"] = TP / max(TP + FN, 1)
    out["f1"] = 2 * TP / max(2 * TP + fp + FN, 1)
    return out


def select(grid: pd.DataFrame, det: str) -> pd.Series:
    g = grid[grid.detector == det]
    ok = g[g.far <= FAR_MAX]
    if len(ok):
        return ok.loc[ok.macro_f1.idxmax()]
    return g.loc[g.far.idxmin()]   # infeasible: least false alarms (flagged in selected.json)


def fig(rep_type: pd.DataFrame, name: str = "e_detect_dev_f1_by_type") -> None:
    import matplotlib.pyplot as plt
    from figs.style import COLORS, FULL, LABELS, apply, savefig
    apply()
    dets = rep_type.detector.unique()
    fig, ax = plt.subplots(figsize=(FULL, 2.4))
    w = 0.8 / len(dets)
    x = np.arange(len(TYPES))
    for i, d in enumerate(dets):
        v = rep_type[rep_type.detector == d].set_index("type").loc[TYPES, "f1"]
        ax.bar(x + i * w - 0.4 + w / 2, v, w, color=COLORS.get(d, "k"), label=LABELS.get(d, d))
    ax.set_xticks(x, TYPES)
    ax.set_ylabel("F1 (development, tuning family)")
    ax.set_ylim(0, 1)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    savefig(fig, name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--low-priority", action="store_true")
    a = ap.parse_args()
    cmd = "python -m experiments.e_detect_dev" + (" --low-priority" if a.low_priority else "")
    with Run("e_detect_dev", cmd) as run:
        t0 = time.time()
        rt = []
        stations = load_dev()
        sel_b2 = json.loads((ROOT / "results/e_recon_dev_interim/latest/selected.json").read_text())
        model = R.LGBMDelta(**sel_b2["lgbm_delta"], name="lgbm_delta")
        model.params["n_jobs"] = R.N_JOBS
        model.fit(stations)
        res = calibration_residuals(model, stations)
        scale = fit_scale(res)
        cal_scores = (res.r.abs() / scale_at(scale, res.g, res.wet)).to_numpy()
        sig4(pd.DataFrame({"g": np.arange(1, scale.shape[1]), "s_dry": scale[0, 1:], "s_wet": scale[1, 1:]})).to_csv(
            run.dir / "scale.csv", index=False)
        rt.append({"step": "model+calibration", "s": round(time.time() - t0, 1)})

        cases = {}
        for seed in CFG["seeds"]["fault_tune"]:
            for k, st in enumerate(stations):
                cases[(seed, st.wban)] = Case(st, seed, k, model, scale)
        mrows = [{"seed": s, "wban": w, "start": c.st.df.index[r["start"]], "length_h": r["length"],
                  "type": r["type"]} for (s, w), c in cases.items() for r in c.recs]
        pd.DataFrame(mrows).to_parquet(run.dir / "masks.parquet")
        sel_cases = [c for (s, _), c in cases.items() if s in SELECT_SEEDS]
        rep_cases = [c for (s, _), c in cases.items() if s in REPORT_SEEDS]
        rt.append({"step": "injection+one-step", "s": round(time.time() - t0, 1)})
        print(f"cases ready {time.time()-t0:.0f}s; windows {len(mrows)}", flush=True)

        # learned baselines: fit on clean development train data
        ifo = IForestDetector().fit([window_features(st.y, st.F["sm10"].to_numpy(), st.F["rain_6h"].to_numpy())[
            (st.split == "train") & st.eligible] for st in stations])
        Wtr = []
        for st in stations:
            X = seq_features(st.y, st.F["sm10"].to_numpy(), st.F["rain_1h"].to_numpy())
            ok = (st.split == "train") & st.eligible
            ends = np.flatnonzero(ok)[::6]
            ends = ends[ends >= SEQ]
            Wtr.append(windows(X, ends))
        t1 = time.time()
        lae = LSTMAE().fit(np.vstack(Wtr))
        rt.append({"step": "lstm_ae fit", "s": round(time.time() - t1, 1)})
        for c in cases.values():
            c.if_score = ifo.score(window_features(c.yobs, c.sm10, c.rain6))
            X = seq_features(c.yobs, c.sm10, c.rain1)
            ends = np.arange(c.lo, c.hi)
            c.ae_score = np.full(len(c.yobs), 0.0)
            c.ae_score[ends] = lae.score(windows(X, ends))
        print(f"baselines ready {time.time()-t0:.0f}s", flush=True)

        # ---- offline (vectorized) detectors
        def evaluate(det, params, fn_online=None, fn_offline=None, which="select"):
            cs_ = sel_cases if which == "select" else rep_cases
            if fn_offline:
                al = [fn_offline(c)[c.lo:c.hi] for c in cs_]
            else:
                al = [fn_online(c) for c in cs_]
            return {"detector": det, **params, **metrics(cs_, al)}

        grid = []
        specs = {
            "rules": [({}, lambda p: (lambda c: c.rules))],
            "crossdepth": [({"thr1": t1, "thr6": t6},
                            (lambda p: (lambda c: crossdepth(c.yobs, c.sm10, c.rain6, p["thr1"], p["thr6"]))))
                           for t1, t6 in product([0.01, 0.015, 0.02, 0.03, 0.05], [0.02, 0.04, 0.06, np.inf])],
            "flagit_like": [({"tau_jump": tj, "plateau_h": ph},
                             (lambda p: (lambda c: flagit_like(c.yobs, c.rain6, p["tau_jump"], p["plateau_h"]))))
                            for tj, ph in product([0.05, 0.1, 0.15, 0.2, 0.3], [6, 9, 12, 24])],
            "iforest": [({"q": q}, (lambda p: (lambda c: IForestDetector.alarms(c.yobs, c.if_score, ifo.threshold(p["q"])))))
                        for q in [0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]],
            "lstm_ae": [({"q": q}, (lambda p: (lambda c: LSTMAE.alarms(c.yobs, c.ae_score, lae.threshold(p["q"])))))
                        for q in [0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]],
        }
        best = {}
        for det, lst in specs.items():
            t1 = time.time()
            for p, mk in lst:
                grid.append(evaluate(det, p, fn_offline=mk(p)))
            b = select(pd.DataFrame(grid), det)
            best[det] = {k: (None if (isinstance(b[k], float) and np.isinf(b[k])) else
                             (float(b[k]) if isinstance(b[k], (float, np.floating)) else b[k]))
                         for k in lst[0][0]}
            best[det]["_feasible"] = bool(b.far <= FAR_MAX)
            rt.append({"step": f"grid {det}", "s": round(time.time() - t1, 1)})
            print(det, best[det], f"far={b.far:.4f} macroF1={b.macro_f1:.3f}", flush=True)

        def online(cfg):
            def fn(c):
                cross = crossdepth(c.yobs, c.sm10, c.rain6, cfg_cross["thr1"], cfg_cross["thr6"]) \
                    if cfg.use_cross else np.zeros(len(c.yobs), bool)
                return run_online(c.pred, c.p1, c.lo, c.hi, scale, cal_scores, cfg, c.rules, cross, c.a0, c.wet)["alarm"]
            return fn

        cfg_cross = {"thr1": best["crossdepth"]["thr1"],
                     "thr6": best["crossdepth"]["thr6"] if best["crossdepth"]["thr6"] is not None else np.inf}
        # CUSUM alone
        t1 = time.time()
        for k_, h_, tr in product([1.0, 2.0, 3.0, 4.0], [5, 10, 20, 40], [12, 24, 48]):
            cfg = HybridConfig(use_rules=False, use_cusum=True, use_cross=False, use_aci=False, k=k_, h=h_, t_reset=tr)
            grid.append(evaluate("cusum", {"k": k_, "h": h_, "t_reset": tr}, fn_online=online(cfg)))
        b = select(pd.DataFrame(grid), "cusum")
        best["cusum"] = {"k": float(b.k), "h": float(b.h), "t_reset": int(b.t_reset), "_feasible": bool(b.far <= FAR_MAX)}
        rt.append({"step": "grid cusum", "s": round(time.time() - t1, 1)})
        print("cusum", best["cusum"], f"far={b.far:.4f} macroF1={b.macro_f1:.3f} {time.time()-t1:.0f}s", flush=True)

        # Hybrid: rules + CUSUM + cross-depth + ACI exceedance; component thresholds scaled by s
        t1 = time.time()
        base_cross = dict(cfg_cross)
        for m_, g_, s_ in product([3, 4, 6, 8], [0.001, 0.005, 0.01, 0.05], [1.0, 1.5, 2.0]):
            cfg_cross = {"thr1": base_cross["thr1"] * s_, "thr6": base_cross["thr6"] * s_}
            cfg = HybridConfig(k=best["cusum"]["k"], h=best["cusum"]["h"] * s_, m=m_, gamma=g_, alpha=ALPHA,
                               t_reset=best["cusum"]["t_reset"])
            grid.append(evaluate("hybrid", {"m": m_, "gamma": g_, "scale": s_}, fn_online=online(cfg)))
        b = select(pd.DataFrame(grid), "hybrid")
        best["hybrid"] = {"m": int(b.m), "gamma": float(b.gamma), "scale": float(b.scale),
                          "k": best["cusum"]["k"], "h": best["cusum"]["h"] * float(b.scale),
                          "thr1": base_cross["thr1"] * float(b.scale),
                          "thr6": (base_cross["thr6"] * float(b.scale)) if np.isfinite(base_cross["thr6"]) else None,
                          "alpha": ALPHA, "t_reset": best["cusum"]["t_reset"], "_feasible": bool(b.far <= FAR_MAX)}
        rt.append({"step": "grid hybrid", "s": round(time.time() - t1, 1)})
        print("hybrid", best["hybrid"], f"far={b.far:.4f} macroF1={b.macro_f1:.3f} {time.time()-t1:.0f}s", flush=True)
        G = pd.DataFrame(grid)
        sig4(G).to_csv(run.dir / "grid.csv", index=False)
        (run.dir / "selected.json").write_text(json.dumps(
            {"note": "B3 selection on tune seeds 11, 23. NOT frozen: frozen.yaml is written only after approval.",
             "far_max": FAR_MAX, **best}, indent=1, default=float))

        # ---- report on REPORT_SEEDS with the selected settings
        rep = []
        for det, lst in specs.items():
            p = {k: v for k, v in best[det].items() if not k.startswith("_")}
            p = {k: (np.inf if v is None else v) for k, v in p.items()}
            mk = lst[0][1]
            rep.append(evaluate(det, best[det], fn_offline=mk(p), which="report"))
        cfg_cross = base_cross
        rep.append(evaluate("cusum", best["cusum"], fn_online=online(HybridConfig(
            use_rules=False, use_cross=False, use_aci=False, k=best["cusum"]["k"], h=best["cusum"]["h"],
            t_reset=best["cusum"]["t_reset"])), which="report"))
        hb = best["hybrid"]
        cfg_cross = {"thr1": hb["thr1"], "thr6": hb["thr6"] if hb["thr6"] is not None else np.inf}
        rep.append(evaluate("hybrid", hb, fn_online=online(HybridConfig(
            k=hb["k"], h=hb["h"], m=hb["m"], gamma=hb["gamma"], alpha=ALPHA, t_reset=hb["t_reset"])), which="report"))
        R_ = pd.DataFrame(rep)
        cols = ["detector", "far", "precision", "recall", "f1", "macro_f1", "fp", "clean_hours"]
        sig4(R_[cols].copy()).to_csv(run.dir / "report_overall.csv", index=False)
        bt = []
        for _, r in R_.iterrows():
            for t in TYPES:
                bt.append({"detector": r.detector, "type": t, "f1": r[f"f1_{t}"], "recall": r[f"recall_{t}"],
                           "windows_detected": r[f"windows_detected_{t}"], "delay_median_h": r[f"delay_median_{t}"]})
        BT = pd.DataFrame(bt)
        sig4(BT.copy()).to_csv(run.dir / "report_by_type.csv", index=False)
        pd.DataFrame(rt).to_csv(run.dir / "runtime.csv", index=False)
        fig(BT)
        run.note = "; ".join(f"{r.detector} FAR {r.far:.3f} macroF1 {r.macro_f1:.3f}" for r in R_.itertuples())
        print(R_[cols].round(4).to_string())
        print(BT.pivot(index="detector", columns="type", values="f1").round(3).to_string())


if __name__ == "__main__":
    main()
