"""E8: ablations of the proposed system on held-out test windows (test family).

Usage: python -m experiments.e8_ablation [--smoke]

Variants (one component removed at a time; everything else frozen):
  full            hybrid-v2 + lgbm_delta + ACI + gate
  no_sm10         lgbm_delta retrained with every SM10 feature neutralized (constant 0)
  no_rain         lgbm_delta retrained with every rain feature neutralized; wet hours still from
                  the gauge so the detector thresholds are unchanged
  no_cusum        hybrid-v2 without the CUSUM component
  no_crossdepth   hybrid-v2 without the cross-depth component
  aci_to_split    ACI step 0 for detector and intervals (= static split conformal)
  gate_to_always  always repair with lgbm_delta on alarm (no abstention)
Seeds: test seeds 101, 202, 303 (to bound the run time; stated in SUMMARY).
Memory: one station at a time, cached per station in results/e8_ablation/_parts_<frozen hash>/,
peak memory per station in RUNLOG.md, pause below 2 GB free RAM.
Outputs: ablation.csv (pooled, by role), ablation_by_station.csv; figs/e8_ablation.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from experiments.e4_faults import gate_params, run_case
from experiments.e_recon_dev import sig4
from experiments.heldout import (SMOKE, HeldoutRun, dev_stations, fault_seeds, inject_sm5, load_station, segments,
                                 setup, stations_to_run)
from experiments.pipeline import Context, finalize, hybrid_cfg
from features.build import STATION_COLS
from policy import gate as G

SM10 = [c for c in STATION_COLS if "sm10" in c] + ["dsm10_since_anchor"]
RAIN = [c for c in STATION_COLS if c.startswith("rain_")]
VARIANTS = ["full", "no_sm10", "no_rain", "no_cusum", "no_crossdepth", "aci_to_split", "gate_to_always"]


def main():
    F = setup()
    with HeldoutRun("e8_ablation") as run:
        t0 = time.time()
        dev = dev_stations()
        ctxs = {"full": Context(F, dev, with_cqr=False),
                "no_sm10": Context(F, dev, with_cqr=False, lgbm_features_drop=SM10),
                "no_rain": Context(F, dev, with_cqr=False, lgbm_features_drop=RAIN)}
        gate, riskaware = gate_params(F)
        h = F["detectors"]["hybrid"]
        cfgs = {"no_cusum": hybrid_cfg(h, gamma_int=F["intervals"]["aci_gamma_int"], use_cusum=False),
                "no_crossdepth": hybrid_cfg(h, gamma_int=F["intervals"]["aci_gamma_int"], use_cross=False),
                "aci_to_split": hybrid_cfg(h, gamma_int=0.0, gamma=0.0)}
        seeds = fault_seeds(F)[:3]
        types = None
        import gc
        import pickle
        from experiments.common import frozen_hash, runlog
        from experiments.memguard import MemoryPause, PeakSampler, free_gb, wait_for_ram
        parts = (run.dir / "parts") if SMOKE else (run.dir.parent / f"_parts_{frozen_hash()}")
        parts.mkdir(parents=True, exist_ok=True)       # per-station cache: a stopped run resumes here
        sampler = PeakSampler()
        for ks, (wban, role) in enumerate(stations_to_run()):
            if (parts / f"{wban}.pkl").exists():
                print(f"{wban} cached", flush=True)
                continue
            try:
                waited = wait_for_ram(2.0, log=lambda m: print(f"{wban}: {m}", flush=True))
            except MemoryPause as e:
                runlog(f"e8_ablation station {wban}", 0, "paused-exit", str(e))
                raise SystemExit(f"stopping cleanly before {wban}: {e}")
            sampler.reset()
            ts = time.time()
            sdet, srep = {}, {}
            st = load_station(wban)
            for spec in segments(st, role):
                for seed in seeds:
                    df_obs, y5, lab, recs, types = inject_sm5(st, spec, seed, ks)
                    for v in VARIANTS:
                        ctx = ctxs.get(v, ctxs["full"])
                        d, P, truth, fault, _ = run_case(ctx, F, st, spec, df_obs, y5, lab, recs, types, gate, riskaware,
                                                         detectors=("hybrid_v2",), cfg=cfgs.get(v), keep_series=False,
                                                         policy_names=("gated_lgbm_aci", "always_lgbm"))
                        pol = "always_lgbm" if v == "gate_to_always" else "gated_lgbm_aci"
                        sdet.setdefault(v, []).append(d["hybrid_v2"])
                        o, s_ = P[pol]
                        srep.setdefault(v, []).append((o, s_, truth, fault, spec.scored))
            srep = {v: tuple(np.concatenate([x[i] for x in lst]) for i in range(5)) for v, lst in srep.items()}
            with open(parts / f"{wban}.pkl", "wb") as f:
                pickle.dump({"role": role, "det": sdet, "rep": srep, "types": types}, f)
            sdet = srep = st = None
            gc.collect()
            pk, fr = sampler.peak_gb(), free_gb()
            if not SMOKE:
                runlog(f"e8_ablation station {wban}", time.time() - ts, "station done",
                       f"peak RSS {pk:.2f} GB; free RAM after {fr:.2f} GB; paused {waited:.0f} s before start")
            print(f"{wban} done {time.time()-t0:.0f}s peak {pk:.2f} GB free {fr:.2f} GB", flush=True)
        det, rep = {}, {}
        for f in sorted(parts.glob("*.pkl")):
            with open(f, "rb") as fh:
                d = pickle.load(fh)
            wban, role, types = f.stem, d["role"], d["types"]
            for v in d["det"]:
                det.setdefault((role, v), []).extend(d["det"][v])
                det[(role, wban, v)] = d["det"][v]
                rep.setdefault((role, v), []).append(d["rep"][v])
                rep[(role, wban, v)] = [d["rep"][v]]

        def table(nkey):
            out = []
            for key in [k for k in det if len(k) == nkey]:
                dm = finalize(det[key], types)
                rm = G.repair_metrics(*(np.concatenate([x[i] for x in rep[key]]) for i in range(5)))
                names = ("role", "variant") if nkey == 2 else ("role", "wban", "variant")
                out.append({**dict(zip(names, key)), "far": dm["far"], "macro_f1": dm["macro_f1"], "f1": dm["f1"],
                            "rmse_fault": rm["rmse_fault"], "rmse_all": rm["rmse_all"],
                            "unresolved_fault": rm["unresolved_fault"], "review_burden_normal": rm["review_burden_normal"]})
            return pd.DataFrame(out)
        A = table(2)
        sig4(A.copy()).to_csv(run.dir / "ablation.csv", index=False)
        sig4(table(3)).to_csv(run.dir / "ablation_by_station.csv", index=False)
        if not SMOKE:
            fig(A[A.role == "heldout"])
        print(A.round(4).to_string())
        run.note = "; ".join(f"{r.role} {r.variant} macroF1 {r.macro_f1:.3f} RMSEf {r.rmse_fault:.4f}"
                             for r in A.itertuples())


NICE = {"full": "Full system", "no_sm10": "\u2212 SM10 features", "no_rain": "\u2212 rain features",
        "no_cusum": "\u2212 CUSUM", "no_crossdepth": "\u2212 cross-depth", "aci_to_split": "ACI \u2192 split CP",
        "gate_to_always": "gate \u2192 always repair"}


def fig(A):
    import matplotlib.pyplot as plt
    from figs.style import FULL, OI, apply, savefig
    apply()
    A = A.set_index("variant").loc[VARIANTS]
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.0), sharey=True)
    for ax, col, lab, sc in zip(axs, ["far", "macro_f1", "rmse_fault", "unresolved_fault"],
                                ["False-alarm rate (%)", "Detection macro-F1", "Fault-hour RMSE", "Unresolved fault hours (%)"],
                                [100, 1, 1, 100]):
        c = [OI["vermillion"] if v == "full" else OI["grey"] for v in A.index]
        ax.barh(range(len(A)), sc * A[col], color=c)
        ax.axvline(sc * A.loc["full", col], color=OI["vermillion"], lw=0.6, ls=":")
        if col == "far":
            ax.axvline(5, color="k", lw=0.6, ls="--")
        ax.set_xlabel(lab)
    axs[0].set_yticks(range(len(A)), [NICE.get(v, v) for v in A.index])
    axs[0].invert_yaxis()
    fig.tight_layout()
    savefig(fig, "e8_ablation")


if __name__ == "__main__":
    import sys
    if "--fig-only" in sys.argv:
        from experiments.common import ROOT
        A = pd.read_csv(ROOT / "results/e8_ablation/latest/ablation.csv")
        fig(A[A.role == "heldout"])
    else:
        main()
