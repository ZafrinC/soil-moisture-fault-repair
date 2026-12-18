"""E4: test-family faults on held-out (and development) test windows: detection and repair.

Usage: python -m experiments.e4_faults [--smoke] [--severity]

Per station x test window x test seed: test-family faults (faults/test_family.py) in
non-overlapping windows over ~10% of scored hours; correlated faults also corrupt SM10.
Every detector (frozen settings) runs on the same corrupted data; every repair policy
(including oracle-mask versions) acts on hybrid-v2 alarms (conventional policy on
baseline-rules alarms).
Memory: one station at a time; per-station results are cached in results/e4_faults/_parts_<frozen hash>/
(a stopped run resumes); peak memory per station is logged in RUNLOG.md; below 2 GB free RAM the run
pauses before the next station.
Outputs: masks.parquet, detection_counts.parquet (per segment x detector), detection_overall.csv,
detection_by_type.csv, detection_by_station.csv, repair_overall.csv, repair_by_station.csv,
series.parquet (hourly truth / observed / label / every policy output, for E9 and E10).
--severity adds a sweep: one fault type at a time, duration x 4 magnitude levels
(faults/severity.py), seed 101, held-out stations -> severity.csv.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from experiments.e_recon_dev import sig4
from experiments.heldout import (SMOKE, HeldoutRun, dev_stations, fault_seeds, inject_sm5, load_station, segments,
                                 setup, stations_to_run)
from experiments.pipeline import Context, Segment, detection_metrics, detector_alarms, finalize, policies
from policy import gate as G

DETECTORS = ("rules", "flagit_like", "crossdepth", "iforest", "lstm_ae", "cusum", "hybrid_v1", "hybrid_v2")


def gate_params(F):
    g, i = F["policy"]["gate"], F["policy"]["risk_aware"]
    inf = lambda v: np.inf if v is None else v
    return {"tau_w": inf(g["tau_w"]), "tau_d": inf(g["tau_d"])}, {"tau_r": inf(i["tau_r"])}


def run_case(ctx, F, st, spec, df_obs, y5, lab, recs, types, gate, riskaware, detectors=DETECTORS, cfg=None,
             keep_series=True, policy_names=None):
    seg = Segment(ctx, st.wban, df_obs, y5, spec.lo, spec.hi, cfg=cfg,
                  gamma_int=F["intervals"]["aci_gamma_int"])
    fault = lab > 0
    al = detector_alarms(seg, detectors)
    det = {d: detection_metrics(a, lab, spec.scored, types, recs, spec.lo) for d, a in al.items()}
    P = policies(seg, gate, riskaware, fault=fault)
    if policy_names:
        P = {k: v for k, v in P.items() if k in policy_names}
    truth = st.y[spec.lo:spec.hi]
    series = None
    if keep_series:
        series = pd.DataFrame({"time": st.df.index[spec.lo:spec.hi], "truth": truth.astype("float32"),
                               "obs": seg.y[spec.lo:spec.hi].astype("float32"), "label": lab.astype("int8"),
                               "scored": spec.scored})
        for k, (o, s) in P.items():
            series[k] = o.astype("float32")
            series[f"st_{k}"] = s.astype("int8")
        series["gated_status"] = P["gated_lgbm_aci"][1].astype("int8") if "gated_lgbm_aci" in P else 0
    return det, P, truth, fault, series


def main():
    F = setup()
    with HeldoutRun("e4_faults") as run:
        t0 = time.time()
        ctx = Context(F, dev_stations(), with_cqr=False, with_learned_detectors=True)
        gate, riskaware = gate_params(F)
        import gc
        import pickle
        from experiments.common import frozen_hash, runlog
        from experiments.memguard import MemoryPause, PeakSampler, free_gb, wait_for_ram
        parts = (run.dir / "parts") if SMOKE else (run.dir.parent / f"_parts_{frozen_hash()}")
        parts.mkdir(parents=True, exist_ok=True)       # per-station cache: a stopped run resumes here
        sampler = PeakSampler()
        types = None
        for ks, (wban, role) in enumerate(stations_to_run()):
            if (parts / f"{wban}.pkl").exists():
                print(f"{wban} cached", flush=True)
                continue
            try:
                waited = wait_for_ram(2.0, log=lambda m: print(f"{wban}: {m}", flush=True))
            except MemoryPause as e:
                runlog(f"e4_faults station {wban}", 0, "paused-exit", str(e))
                raise SystemExit(f"stopping cleanly before {wban}: {e}")
            sampler.reset()
            ts = time.time()
            det_rows, masks, series = [], [], []
            st = load_station(wban)
            for spec in segments(st, role):
                for seed in fault_seeds(F):
                    df_obs, y5, lab, recs, types = inject_sm5(st, spec, seed, ks)
                    det, P, truth, fault, ser = run_case(ctx, F, st, spec, df_obs, y5, lab, recs, types, gate, riskaware)
                    for d, c in det.items():
                        det_rows.append({"wban": wban, "role": role, "window": spec.window, "seed": seed,
                                         "detector": d, "counts": c})
                    masks += [{"wban": wban, "window": spec.window, "seed": seed, "start": st.df.index[r["start"]],
                               "length_h": r["length"], "type": r["type"], "base": r.get("base", r["type"]),
                               "altered_h": r.get("altered_h", np.nan)} for r in recs]
                    series.append(ser.assign(wban=wban, role=role, window=spec.window, seed=seed))
            pd.concat(series, ignore_index=True).to_parquet(parts / f"{wban}_series.parquet")
            with open(parts / f"{wban}.pkl", "wb") as f:      # written last: marks the station complete
                pickle.dump({"det": det_rows, "masks": masks, "types": types}, f)
            det_rows = masks = series = st = None
            gc.collect()
            pk, fr = sampler.peak_gb(), free_gb()
            if not SMOKE:
                runlog(f"e4_faults station {wban}", time.time() - ts, "station done",
                       f"peak RSS {pk:.2f} GB; free RAM after {fr:.2f} GB; paused {waited:.0f} s before start")
            print(f"{wban} done {time.time()-t0:.0f}s peak {pk:.2f} GB free {fr:.2f} GB", flush=True)
        det_rows, masks = [], []
        for f in sorted(parts.glob("*.pkl")):
            with open(f, "rb") as fh:
                d = pickle.load(fh)
            det_rows += d["det"]
            masks += d["masks"]
            types = d["types"]
        pd.DataFrame(masks).to_parquet(run.dir / "masks.parquet")
        S = pd.concat([pd.read_parquet(f) for f in sorted(parts.glob("*_series.parquet"))], ignore_index=True)
        S.to_parquet(run.dir / "series.parquet")
        pols = [c[3:] for c in S.columns if c.startswith("st_")]
        rep_acc = {}
        for (role, wban), d in S.groupby(["role", "wban"]):
            for k in pols:
                rep_acc[(role, wban, k)] = [(d[k].to_numpy(float), d[f"st_{k}"].to_numpy(), d.truth.to_numpy(float),
                                             d.label.to_numpy() > 0, d.scored.to_numpy())]
        Dt = pd.DataFrame(det_rows)
        Dt.assign(counts=Dt.counts.map(lambda c: {k: v for k, v in c.items()})).to_pickle(run.dir / "detection_counts.pkl")

        def det_table(keys):
            out = []
            for key, d in Dt.groupby(keys):
                key = key if isinstance(key, tuple) else (key,)
                out.append({**dict(zip(keys, key)), **finalize(list(d.counts), types)})
            return pd.DataFrame(out)
        DO = det_table(["role", "detector"])
        cols = ["role", "detector", "far", "precision", "recall", "f1", "macro_f1", "fp", "clean_hours"]
        sig4(DO[cols].copy()).to_csv(run.dir / "detection_overall.csv", index=False)
        bt = [{"role": r.role, "detector": r.detector, "type": t, "f1": getattr(r, f"f1_{t}"),
               "precision": getattr(r, f"precision_{t}"), "recall": getattr(r, f"recall_{t}"),
               "windows_detected": getattr(r, f"windows_detected_{t}"),
               "delay_median_h": getattr(r, f"delay_median_{t}"), "n_windows": getattr(r, f"n_windows_{t}")}
              for r in DO.itertuples() for t in types]
        sig4(pd.DataFrame(bt)).to_csv(run.dir / "detection_by_type.csv", index=False)
        DS = det_table(["role", "wban", "detector"])
        sig4(DS[["role", "wban", "detector", "far", "precision", "recall", "f1", "macro_f1"]].copy()).to_csv(
            run.dir / "detection_by_station.csv", index=False)

        def rep_table(groups):
            out = []
            for key, lst in groups:
                m = G.repair_metrics(*(np.concatenate([x[i] for x in lst]) for i in range(5)))
                out.append({**key, **m})
            return pd.DataFrame(out)
        by_st = rep_table([({"role": r, "wban": w, "policy": p}, v) for (r, w, p), v in rep_acc.items()])
        sig4(by_st).to_csv(run.dir / "repair_by_station.csv", index=False)
        pooled = {}
        for (r, w, p), v in rep_acc.items():
            pooled.setdefault((r, p), []).extend(v)
        ov = rep_table([({"role": r, "policy": p}, v) for (r, p), v in pooled.items()])
        sig4(ov).to_csv(run.dir / "repair_overall.csv", index=False)
        print(DO[cols].round(4).to_string())
        print(ov[["role", "policy", "rmse_all", "rmse_fault", "unresolved_fault", "review_burden_normal"]].round(5).to_string())
        if "--severity" in sys.argv and not SMOKE:
            severity(ctx, F, gate, riskaware, run.dir)
        if not SMOKE:
            fig_f1(pd.DataFrame(bt))
        run.note = "; ".join(f"{r.role} {r.detector} FAR {r.far:.3f} macroF1 {r.macro_f1:.3f}" for r in DO.itertuples()
                             if r.detector in ("rules", "flagit_like", "hybrid_v2"))


def severity(ctx, F, gate, riskaware, out_dir):
    from faults import severity as SV
    from faults import test_family as XF
    rows = []
    for ks, (wban, role) in enumerate(stations_to_run()):
        if role != "heldout":
            continue
        st = load_station(wban)
        for spec in segments(st, role):
            for kind, dur, lvl, mag in SV.grid([t for t in XF.TYPES if t in SV.LEVELS]):
                df_obs, y5, lab, recs, types = inject_sm5(st, spec, 101, ks, types=(kind,), lengths=[dur], magnitude=mag)
                det, P, truth, fault, _ = run_case(ctx, F, st, spec, df_obs, y5, lab, recs, types, gate, riskaware,
                                                   detectors=("rules", "flagit_like", "hybrid_v2"), keep_series=False,
                                                   policy_names=("always_locf", "gated_lgbm_aci", "risk_aware"))
                for d, c in det.items():
                    rows.append({"wban": wban, "type": kind, "duration_h": dur, "level": lvl, "magnitude": mag,
                                 "detector": d, "counts": c})
    S = pd.DataFrame(rows)
    out = []
    for (kind, dur, lvl, d), g in S.groupby(["type", "duration_h", "level", "detector"]):
        m = finalize(list(g.counts), (kind,))
        out.append({"type": kind, "duration_h": dur, "level": lvl, "detector": d, "recall": m[f"recall_{kind}"],
                    "windows_detected": m[f"windows_detected_{kind}"], "far": m["far"]})
    sig4(pd.DataFrame(out)).to_csv(out_dir / "severity.csv", index=False)


def fig_f1(bt):
    """Held-out, test family: per-type F1 (top) and recall (bottom). Per-type precision charges every
    false alarm on uncorrupted hours to each type, so per-type F1 is low for all detectors."""
    import matplotlib.pyplot as plt
    from figs.style import COLORS, FULL, LABELS, apply, savefig
    apply()
    b = bt[bt.role == "heldout"]
    dets = ["rules", "flagit_like", "iforest", "lstm_ae", "cusum", "hybrid_v2"]
    names = {"flagit_like": "Flagit-like", "iforest": "Isolation Forest", "lstm_ae": "LSTM-AE", "cusum": "CUSUM only"}
    tnames = {"exp_drift": "exp. drift", "rain_coincident": "rain-\ncoincident", "correlated": "two-depth\ncorrelated",
              "stuck_last_24": "stuck last\n24 h", "stuck_last_48": "stuck last\n48 h", "stuck_jitter": "stuck\n+ jitter",
              "stuck_constant": "stuck\nconstant"}
    types = list(dict.fromkeys(b.type))
    fig, axs = plt.subplots(2, 1, figsize=(FULL, 3.6), sharex=True)
    w = 0.8 / len(dets)
    x = np.arange(len(types))
    for ax, met, lab in ((axs[0], "f1", "F1"), (axs[1], "recall", "Recall")):
        for i, d in enumerate(dets):
            k = d if d != "hybrid_v2" else "hybrid"
            v = b[b.detector == d].set_index("type").reindex(types)[met]
            ax.bar(x + i * w - 0.4 + w / 2, v, w, color=COLORS.get(k, "0.5"), label=LABELS.get(k, names.get(d, d)))
        ax.set_ylabel(lab)
        ax.set_ylim(0, 1.0 if met == "recall" else max(0.1, float(b.f1.max()) * 1.15))
    axs[1].set_xticks(x, [tnames.get(t, t.replace("_", " ")) for t in types], fontsize=7)
    axs[0].legend(ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7)
    fig.tight_layout()
    savefig(fig, "e4_detection_f1_by_type")


def redraw():
    from experiments.common import ROOT
    fig_f1(pd.read_csv(ROOT / "results/e4_faults/latest/detection_by_type.csv"))


if __name__ == "__main__":
    redraw() if "--fig-only" in sys.argv else main()
