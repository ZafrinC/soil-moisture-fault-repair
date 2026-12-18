"""E5: robustness when the detector's own inputs fail (SM10, precipitation, air temperature).

Usage: python -m experiments.e5_input_faults [--smoke]

Per station x test window x test seed, input faults (faults/input_faults.py) are placed in
24/48/96 h windows covering ~10% of scored hours. Two scenarios:
  input_only   SM5 clean: every SM5 alarm is a false alarm; reported separately inside and
               outside input-fault windows
  input+sm5    SM5 also carries test-family faults (all types except 'correlated', which would
               overwrite the corrupted SM10)
Detectors: conventional rules, Flagit-like, hybrid-v2. Policies: always-LOCF, conventional risk-aware,
gated LGBM + ACI.
Memory: one station at a time, cached per station in results/e5_input_faults/_parts_<frozen hash>/,
peak memory per station in RUNLOG.md, pause below 2 GB free RAM.
Outputs: far_input_only.csv, detection_input_sm5.csv, repair.csv (by scenario, input-fault type
present or not), masks.parquet.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from experiments.e4_faults import gate_params, run_case
from experiments.e_recon_dev import sig4
from experiments.heldout import (SMOKE, HeldoutRun, dev_stations, fault_seeds, inject_sm5, load_station, segments,
                                 setup, stations_to_run)
from experiments.pipeline import Context, Segment, detector_alarms, finalize, policies
from faults import input_faults as IF
from faults import test_family as XF
from faults.placement import place_windows
from policy import gate as G

DETS = ("rules", "flagit_like", "hybrid_v2")
POLS = ("always_locf", "risk_aware", "gated_lgbm_aci")


def main():
    F = setup()
    with HeldoutRun("e5_input_faults") as run:
        t0 = time.time()
        ctx = Context(F, dev_stations(), with_cqr=False)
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
                runlog(f"e5_input_faults station {wban}", 0, "paused-exit", str(e))
                raise SystemExit(f"stopping cleanly before {wban}: {e}")
            sampler.reset()
            ts = time.time()
            far_rows, det_rows, rep_acc, masks = [], [], {}, []
            st = load_station(wban)
            for spec in segments(st, role):
                for seed in fault_seeds(F):
                    rng = np.random.default_rng([seed, ks, spec.window, 5])
                    cand = np.zeros(len(st.y), bool)
                    cand[spec.lo:spec.hi] = spec.scored
                    win = place_windows(st.eligible, cand, list(IF.LENGTHS), rng)
                    df_in, ilab, irecs = IF.inject(st.df, win, rng)
                    ilab = ilab[spec.lo:spec.hi]
                    masks += [{"wban": wban, "window": spec.window, "seed": seed, "start": st.df.index[r["start"]],
                               "length_h": r["length"], "type": r["type"]} for r in irecs]
                    # scenario 1: SM5 clean, inputs corrupted -> every SM5 alarm is false
                    seg = Segment(ctx, wban, df_in, st.y.copy(), spec.lo, spec.hi,
                                  gamma_int=F["intervals"]["aci_gamma_int"])
                    al = detector_alarms(seg, DETS)
                    for d, a in al.items():
                        for k, t in enumerate(IF.TYPES, 1):
                            m = spec.scored & (ilab == k)
                            far_rows.append({"wban": wban, "role": role, "detector": d, "where": t,
                                             "fa": int((a & m).sum()), "n": int(m.sum())})
                        m = spec.scored & (ilab == 0)
                        far_rows.append({"wban": wban, "role": role, "detector": d, "where": "no_input_fault",
                                         "fa": int((a & m).sum()), "n": int(m.sum())})
                    nofault = np.zeros(spec.hi - spec.lo, bool)
                    truth = st.y[spec.lo:spec.hi]
                    for p_, (o, s_) in policies(seg, gate, riskaware).items():
                        if p_ in POLS:
                            rep_acc.setdefault(("input_only", role, p_), []).append((o, s_, truth, nofault, spec.scored))
                    # scenario 2: SM5 faults on top
                    xt = None if SMOKE else tuple(t for t in XF.TYPES if t != "correlated")
                    df_obs, y5, lab, recs, types = inject_sm5(st, spec, seed, ks, types=xt, df_base=df_in)
                    det, P, truth, fault, _ = run_case(ctx, F, st, spec, df_obs, y5, lab, recs, types, gate, riskaware,
                                                       detectors=DETS, keep_series=False, policy_names=POLS)
                    for d, c in det.items():
                        det_rows.append({"role": role, "detector": d, "counts": c})
                    for p_, (o, s_) in P.items():
                        rep_acc.setdefault(("input+sm5", role, p_), []).append((o, s_, truth, fault, spec.scored))
            rep_cat = {k: tuple(np.concatenate([x[i] for x in v]) for i in range(5)) for k, v in rep_acc.items()}
            with open(parts / f"{wban}.pkl", "wb") as f:
                pickle.dump({"far": far_rows, "det": det_rows, "rep": rep_cat, "masks": masks, "types": types}, f)
            far_rows = det_rows = rep_acc = rep_cat = masks = st = seg = None
            gc.collect()
            pk, fr = sampler.peak_gb(), free_gb()
            if not SMOKE:
                runlog(f"e5_input_faults station {wban}", time.time() - ts, "station done",
                       f"peak RSS {pk:.2f} GB; free RAM after {fr:.2f} GB; paused {waited:.0f} s before start")
            print(f"{wban} done {time.time()-t0:.0f}s peak {pk:.2f} GB free {fr:.2f} GB", flush=True)
        far_rows, det_rows, rep_acc, masks = [], [], {}, []
        for f in sorted(parts.glob("*.pkl")):
            with open(f, "rb") as fh:
                d = pickle.load(fh)
            far_rows += d["far"]
            det_rows += d["det"]
            masks += d["masks"]
            types = d["types"]
            for k, v in d["rep"].items():
                rep_acc.setdefault(k, []).append(v)
        pd.DataFrame(masks).to_parquet(run.dir / "masks.parquet")
        FA = pd.DataFrame(far_rows).groupby(["role", "detector", "where"])[["fa", "n"]].sum().reset_index()
        FA["far"] = FA.fa / FA.n.replace(0, np.nan)
        sig4(FA).to_csv(run.dir / "far_input_only.csv", index=False)
        Dt = pd.DataFrame(det_rows)
        out = [{"role": r, "detector": d, **finalize(list(g.counts), types)} for (r, d), g in Dt.groupby(["role", "detector"])]
        sig4(pd.DataFrame(out)[["role", "detector", "far", "precision", "recall", "f1", "macro_f1"]]).to_csv(
            run.dir / "detection_input_sm5.csv", index=False)
        rep = [{"scenario": sc, "role": r, "policy": p_,
                **G.repair_metrics(*(np.concatenate([x[i] for x in lst]) for i in range(5)))}
               for (sc, r, p_), lst in rep_acc.items()]
        sig4(pd.DataFrame(rep)).to_csv(run.dir / "repair.csv", index=False)
        print(FA.pivot_table(index=["role", "where"], columns="detector", values="far").round(4).to_string())
        run.note = "; ".join(f"{r.role} {r.detector} {r.where} FAR {r.far:.3f}" for r in FA.itertuples()
                             if r.detector == "hybrid_v2")


if __name__ == "__main__":
    main()
