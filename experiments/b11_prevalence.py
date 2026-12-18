"""B11 part C (M4): fault-prevalence sensitivity on the held-out set (evaluation only, frozen settings).

Usage: python -m experiments.b11_prevalence

E4 protocol on the 20 held-out stations, test seeds 101, 202, 303, test fault family, the same 9 test windows and
placement indices; only the placement target changes: faults cover ~1%, 5%, 10% or 20% of scored eligible hours.
At 10% the injections are identical to E4 (same rng stream), so 10% reproduces E4 on seeds 101-303.
Detectors: hybrid-v2 (proposed), conventional rules. Policies: gated (hybrid-v2 alarms), always-LOCF, conventional
risk-aware (conventional-rule alarms), no repair, oracle gated.
Outputs: results/b11_prevalence/<ts>/{detection.csv, repair.csv, detection_by_station.csv, repair_by_station.csv};
cached per station in _parts_<frozen hash>/.
"""
from __future__ import annotations

import gc
import pickle
import time

import numpy as np
import pandas as pd

from experiments.b10_score import station_list
from experiments.common import Run, frozen_hash, require_frozen, runlog
from experiments.e4_faults import gate_params
from experiments.e_recon_dev import sig4
from experiments.heldout import dev_stations, load_station, segments
from experiments.memguard import MemoryPause, PeakSampler, free_gb, wait_for_ram
from experiments.pipeline import Context, Segment, detection_metrics, finalize, policies
from faults import test_family as XF
from policy import gate as G

PREV = [0.01, 0.05, 0.10, 0.20]
SEEDS = [101, 202, 303]
POLS = ["none", "always_locf", "risk_aware", "gated_lgbm_aci", "oracle_gated"]


def inject(st, spec, seed, k, coverage):
    """inject_sm5 (experiments/heldout.py) with the placement coverage as a parameter."""
    rng = np.random.default_rng([seed, k, spec.window])
    cand = np.zeros(len(st.y), bool)
    cand[spec.lo:spec.hi] = spec.scored
    win = XF.place(st.eligible, cand, st.F["rain_1h"].to_numpy(), rng, coverage=coverage)
    y10 = st.df["SOIL_MOISTURE_10"].where(st.df["elig_sm10"]).to_numpy(float)
    y5, y10o, lab, recs = XF.inject(st.y, y10, win, rng)
    df = st.df
    if np.any(np.isfinite(y10o) & (np.abs(np.nan_to_num(y10o) - np.nan_to_num(y10)) > 1e-9)):
        df = df.copy()
        df["SOIL_MOISTURE_10"] = np.where(np.isfinite(y10o), y10o, df["SOIL_MOISTURE_10"]).astype("float32")
    return df, y5, lab[spec.lo:spec.hi], recs


def main() -> None:
    F = require_frozen()
    with Run("b11_prevalence", "python -m experiments.b11_prevalence") as run:
        t0 = time.time()
        ctx = Context(F, dev_stations(), with_cqr=False)
        gate, riskaware = gate_params(F)
        gint = F["intervals"]["aci_gamma_int"]
        parts = run.dir.parent / f"_parts_{frozen_hash()}"
        parts.mkdir(parents=True, exist_ok=True)
        SL = station_list("heldout_posthoc")
        sampler = PeakSampler()
        for r in SL.itertuples():
            if (parts / f"{r.wban}.pkl").exists():
                print(f"{r.wban} cached", flush=True)
                continue
            try:
                waited = wait_for_ram(2.5, max_wait_s=float("inf"), log=lambda m: print(f"{r.wban}: {m}", flush=True))
            except MemoryPause as e:
                raise SystemExit(str(e))
            sampler.reset()
            ts = time.time()
            st = load_station(r.wban)
            det, rep, prev_real = [], {}, []
            for spec in segments(st, "heldout"):
                for seed in SEEDS:
                    for cov in PREV:
                        df_obs, y5, lab, recs = inject(st, spec, seed, int(r.k), cov)
                        fault = lab > 0
                        seg = Segment(ctx, st.wban, df_obs, y5, spec.lo, spec.hi, gamma_int=gint)
                        for d, a in (("hybrid_v2", seg.alarm), ("rules", seg.rules[spec.lo:spec.hi])):
                            det.append({"prevalence": cov, "seed": seed, "detector": d,
                                        "counts": detection_metrics(a, lab, spec.scored, XF.TYPES, recs, spec.lo)})
                        P = policies(seg, gate, riskaware, fault=fault)
                        for k in POLS:
                            o, s = P[k]
                            rep.setdefault((cov, k), []).append((o, s, st.y[spec.lo:spec.hi], fault, spec.scored))
                        prev_real.append({"prevalence": cov, "seed": seed, "fault_h": int((fault & spec.scored).sum()),
                                          "scored_h": int(spec.scored.sum())})
            rep = {k: tuple(np.concatenate([x[i] for x in v]) for i in range(5)) for k, v in rep.items()}
            with open(parts / f"{r.wban}.pkl", "wb") as f:
                pickle.dump({"det": det, "rep": rep, "prev": prev_real}, f)
            st = det = rep = None
            gc.collect()
            pk, fr = sampler.peak_gb(), free_gb()
            runlog(f"b11_prevalence station {r.wban}", time.time() - ts, "station done",
                   f"peak RSS {pk:.2f} GB; free RAM after {fr:.2f} GB; paused {waited:.0f} s before start")
            print(f"{r.wban} done {time.time()-ts:.0f}s (total {time.time()-t0:.0f}s) peak {pk:.2f} GB", flush=True)

        P = {}
        for w in SL.wban:
            with open(parts / f"{w}.pkl", "rb") as fh:
                P[w] = pickle.load(fh)
        Dt = pd.DataFrame([{**d, "wban": w} for w, p in P.items() for d in p["det"]])
        DO, DS = [], []
        for (cov, d), g in Dt.groupby(["prevalence", "detector"]):
            DO.append({"prevalence": cov, "detector": d, **{k: v for k, v in finalize(list(g.counts), XF.TYPES).items()
                                                             if k in ("far", "precision", "recall", "f1", "macro_f1")}})
        for (cov, d, w), g in Dt.groupby(["prevalence", "detector", "wban"]):
            DS.append({"prevalence": cov, "detector": d, "wban": w,
                       **{k: v for k, v in finalize(list(g.counts), XF.TYPES).items() if k in ("far", "f1", "macro_f1")}})
        DO, DS = pd.DataFrame(DO), pd.DataFrame(DS)
        DO["stations_far_gt_5pct"] = [int((DS[(DS.prevalence == r.prevalence) & (DS.detector == r.detector)].far > 0.05).sum())
                                      for r in DO.itertuples()]
        pr = pd.DataFrame([x for p in P.values() for x in p["prev"]]).groupby("prevalence")[["fault_h", "scored_h"]].sum()
        DO["realised_prevalence"] = DO.prevalence.map(pr.fault_h / pr.scored_h)
        RO, RS = [], []
        for cov in PREV:
            for k in POLS:
                RO.append({"prevalence": cov, "policy": k,
                           **G.repair_metrics(*(np.concatenate([p["rep"][(cov, k)][i] for p in P.values()]) for i in range(5)))})
                for w, p in P.items():
                    RS.append({"prevalence": cov, "policy": k, "wban": w, **G.repair_metrics(*p["rep"][(cov, k)])})
        RO, RS = pd.DataFrame(RO), pd.DataFrame(RS)
        sig4(DO).to_csv(run.dir / "detection.csv", index=False)
        sig4(DS).to_csv(run.dir / "detection_by_station.csv", index=False)
        sig4(RO).to_csv(run.dir / "repair.csv", index=False)
        sig4(RS).to_csv(run.dir / "repair_by_station.csv", index=False)
        print(DO.round(4).to_string())
        print(RO[["prevalence", "policy", "rmse_all", "rmse_fault", "unresolved_fault", "review_burden_normal"]].round(5).to_string())
        run.note = "; ".join(f"{r.prevalence:g} {r.policy} rmse_fault {r.rmse_fault:.4f}" for r in RO.itertuples()
                             if r.policy in ("gated_lgbm_aci", "always_locf"))


if __name__ == "__main__":
    main()
