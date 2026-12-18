"""E7: comparisons on held-out stations (reads E4 outputs; reconstructors re-scored on held-out).

Usage: python -m experiments.e7_compare [--smoke] [--skip-deep]

1. Detectors: development tune (B3, tuning family) vs development test windows vs held-out test
   windows (test family): FAR, macro-F1, F1 -> detectors.csv (the shift gap).
2. Policies: held-out repair metrics and the RMSE-vs-unresolved Pareto front -> policies.csv,
   figs/e7_pareto.
3. Reconstructors: all 10 B2 methods (frozen hyperparameters, fitted on development train) on
   held-out test windows, SM5 hidden in gap blocks (3-48 h, ~10% of scored hours, test seeds)
   -> recon_overall.csv, recon_by_gap.csv, recon_by_station.csv. --skip-deep drops SAITS/BRITS.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.common import ROOT
from experiments.e_recon_dev import LENGTHS, evaluate, sig4, summarize
from experiments.heldout import (SMOKE, HeldoutRun, dev_stations, fault_seeds, load_station, segments, setup,
                                 stations_to_run)
from faults.placement import place_windows
from models import reconstructors as R


def latest(exp, f):
    return pd.read_csv(ROOT / f"results/{exp}/latest/{f}")


def main():
    F = setup()
    with HeldoutRun("e7_compare") as run:
        if not SMOKE:
            d4 = latest("e4_faults", "detection_overall.csv")
            dv = latest("e_detect_dev_v2", "report_overall.csv").assign(role="dev-tune (tuning family)")
            dv["detector"] = dv.detector.replace({"hybrid_v2": "hybrid_v2"})
            cols = ["role", "detector", "far", "precision", "recall", "f1", "macro_f1"]
            sig4(pd.concat([dv[cols], d4[cols]])).to_csv(run.dir / "detectors.csv", index=False)
            p4 = latest("e4_faults", "repair_overall.csv")
            sig4(p4).to_csv(run.dir / "policies.csv", index=False)
            fig_pareto(p4[p4.role == "heldout"])
        rec = recon(F, "--skip-deep" in sys.argv)
        for name, d in rec.items():
            sig4(d).to_csv(run.dir / f"{name}.csv", index=False)
        run.note = "; ".join(f"{r.role} {r.method} RMSE {r.rmse:.4f}" for r in rec["recon_overall"].itertuples())


def recon(F, skip_deep):
    dev = dev_stations()
    rc = F["reconstructors"]
    models = [R.LOCF(), R.TrainMean(), R.LinearInterp(), R.Kalman(), R.KNN(), R.RFNoLag(),
              R.LGBMDelta(**rc["lgbm_delta"], name="lgbm_delta"), R.LGBMDelta(**rc["lgbm_edge"], name="lgbm_edge")]
    if not skip_deep and not SMOKE:
        models += [R.SAITSModel(), R.BRITSModel()]
    data = R.training_rows(dev, "train", np.random.default_rng(R.SEED))
    for m in models:
        m.fit(dev, data) if isinstance(m, R.LGBMDelta) else m.fit(dev)
    import gc
    import time
    from experiments.common import frozen_hash, runlog
    from experiments.memguard import MemoryPause, PeakSampler, free_gb, wait_for_ram
    tag = "deep" if any(m.name in ("saits", "brits") for m in models) else "nodeep"
    parts = (ROOT / "results/e7_compare" / f"_parts_{frozen_hash()}_{tag}") if not SMOKE else \
        (Path(os.environ.get("SMFR_SMOKE_DIR", ".")) / "e7_parts")
    parts.mkdir(parents=True, exist_ok=True)       # per-station cache: a stopped run resumes here
    sampler = PeakSampler()
    for ks, (wban, role) in enumerate(stations_to_run()):
        if (parts / f"{wban}.parquet").exists():
            print(f"{wban} cached", flush=True)
            continue
        try:
            waited = wait_for_ram(2.0, log=lambda m: print(f"{wban}: {m}", flush=True))
        except MemoryPause as e:
            runlog(f"e7_compare station {wban}", 0, "paused-exit", str(e))
            raise SystemExit(f"stopping cleanly before {wban}: {e}")
        sampler.reset()
        ts = time.time()
        st = load_station(wban)
        cand = np.zeros(len(st.y), bool)
        for spec in segments(st, role):
            cand[spec.lo:spec.hi] = spec.scored
        masks = {}
        for seed in fault_seeds(F):
            masks[(seed, wban)] = place_windows(st.eligible, cand, LENGTHS, np.random.default_rng([seed, ks, 7]))
        errs = [evaluate(m, [st], masks, fault_seeds(F)).assign(method=m.name, causal=m.causal, role=role)
                for m in models]
        pd.concat(errs, ignore_index=True).to_parquet(parts / f"{wban}.parquet")
        errs = st = None
        gc.collect()
        pk, fr = sampler.peak_gb(), free_gb()
        if not SMOKE:
            runlog(f"e7_compare station {wban}", time.time() - ts, "station done",
                   f"peak RSS {pk:.2f} GB; free RAM after {fr:.2f} GB; paused {waited:.0f} s before start")
        print(f"{wban} done peak {pk:.2f} GB free {fr:.2f} GB", flush=True)
    errs = [pd.read_parquet(f) for f in sorted(parts.glob("*.parquet"))]
    E = pd.concat(errs, ignore_index=True)
    return {"recon_overall": summarize(E, ["role", "method", "causal"]).sort_values(["role", "rmse"]),
            "recon_by_gap": summarize(E, ["role", "method", "gap"]),
            "recon_by_station": summarize(E, ["role", "wban", "method"])}


NICE = {"none": "No repair", "always_locf": "Always LOCF", "always_rf": "Always RF without lags",
        "always_lgbm": "Always anchored LightGBM", "risk_aware": "Conventional risk-aware", "gated_lgbm_aci": "Gated (proposed)",
        "oracle_locf": "Oracle LOCF", "oracle_rf": "Oracle RF without lags", "oracle_lgbm": "Oracle anchored LightGBM",
        "oracle_gated": "Oracle gated"}
OFFSET = {"always_locf": (4, 3), "always_lgbm": (4, -5), "always_rf": (4, -9), "none": (3, 4), "gated_lgbm_aci": (5, -10), "oracle_locf": (4, 2), "oracle_lgbm": (4, -7),
          "oracle_gated": (-4, 5)}


def fig_pareto(p):
    import matplotlib.pyplot as plt
    from figs.style import COLORS, SINGLE, apply, savefig
    apply()
    fig, ax = plt.subplots(figsize=(SINGLE, 2.6))
    for r in p.itertuples():
        orc = r.policy.startswith("oracle")
        ax.plot(100 * r.unresolved_fault, r.rmse_fault, "o" if not orc else "x", ms=4,
                color=COLORS.get(r.policy, "0.4"))
        dx, dy = OFFSET.get(r.policy, (4, 2))
        ax.annotate(NICE.get(r.policy, r.policy), (100 * r.unresolved_fault, r.rmse_fault), fontsize=5.5,
                    xytext=(dx, dy), textcoords="offset points", ha="right" if dx < 0 else "left")
    ax.set_xlabel("Unresolved fault hours (%)")
    ax.set_ylabel("Fault-hour RMSE (m$^3$ m$^{-3}$)")
    fig.tight_layout()
    savefig(fig, "e7_pareto")


if __name__ == "__main__":
    if "--fig-only" in sys.argv:
        p4 = latest("e4_faults", "repair_overall.csv")
        fig_pareto(p4[p4.role == "heldout"])
    else:
        main()
