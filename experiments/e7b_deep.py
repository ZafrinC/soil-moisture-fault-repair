"""E7b: SAITS and BRITS on held-out gap blocks (deferred part of E7).

Usage: python -m experiments.e7b_deep [--smoke]

Same fixed small configs as B2 (models/reconstructors.py), fitted once on the development train
split (model seed 42, CPU, at most 3 threads); weights are saved under
results/e7b_deep/_models_<frozen hash>/ so a stopped run does not re-fit. Scored with the same
gap blocks as E7 (rng [seed, ks, 7], 3-48 h, test seeds), one station at a time with a cache.
Both are offline (bidirectional within 96 h windows); labelled non-causal.
Outputs: recon_overall.csv, recon_by_gap.csv, recon_by_station.csv for all 10 reconstructors
(the 8 E7 methods are read from E7's station cache, not re-run); fit_time.csv.
"""
from __future__ import annotations

import gc
import os
import pickle
import time

import numpy as np
import pandas as pd

from experiments.common import ROOT, frozen_hash, runlog
from experiments.e_recon_dev import LENGTHS, evaluate, sig4, summarize
from experiments.heldout import (SMOKE, HeldoutRun, dev_stations, fault_seeds, load_station, segments, setup,
                                 stations_to_run)
from experiments.memguard import MemoryPause, PeakSampler, free_gb, wait_for_ram
from faults.placement import place_windows
from models import reconstructors as R


def fitted(cls, dev, mdir):
    f = mdir / f"{cls.name}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh), 0.0
    import torch
    torch.manual_seed(R.SEED)
    np.random.seed(R.SEED)
    t = time.time()
    m = cls().fit(dev)
    dt = time.time() - t
    with open(f, "wb") as fh:
        pickle.dump(m, fh)
    runlog(f"e7b_deep fit {cls.name}", dt, "fitted", f"development train split; saved {f.name}")
    return m, dt


def main():
    F = setup()
    import torch
    torch.set_num_threads(int(os.environ.get("SMFR_NJOBS", "3")))
    with HeldoutRun("e7b_deep") as run:
        tag = frozen_hash()
        mdir = (run.dir / "models") if SMOKE else (run.dir.parent / f"_models_{tag}")
        mdir.mkdir(parents=True, exist_ok=True)
        dev = dev_stations()
        models, ft = [], []
        for cls in (R.BRITSModel, R.SAITSModel):
            m, dt = fitted(cls, dev, mdir)
            models.append(m)
            ft.append({"method": m.name, "fit_s": dt, "reused": dt == 0.0})
            print(f"{m.name} ready ({dt:.0f} s)", flush=True)
        pd.DataFrame(ft).to_csv(run.dir / "fit_time.csv", index=False)
        parts = (run.dir / "parts") if SMOKE else (run.dir.parent / f"_parts_{tag}")
        parts.mkdir(parents=True, exist_ok=True)
        sampler = PeakSampler()
        for ks, (wban, role) in enumerate(stations_to_run()):
            if (parts / f"{wban}.parquet").exists():
                print(f"{wban} cached", flush=True)
                continue
            try:
                waited = wait_for_ram(2.0, log=lambda m_: print(f"{wban}: {m_}", flush=True))
            except MemoryPause as e:
                runlog(f"e7b_deep station {wban}", 0, "paused-exit", str(e))
                raise SystemExit(f"stopping cleanly before {wban}: {e}")
            sampler.reset()
            ts = time.time()
            st = load_station(wban)
            cand = np.zeros(len(st.y), bool)
            for spec in segments(st, role):
                cand[spec.lo:spec.hi] = spec.scored
            masks = {(seed, wban): place_windows(st.eligible, cand, LENGTHS, np.random.default_rng([seed, ks, 7]))
                     for seed in fault_seeds(F)}
            errs = [evaluate(m, [st], masks, fault_seeds(F)).assign(method=m.name, causal=m.causal, role=role)
                    for m in models]
            pd.concat(errs, ignore_index=True).to_parquet(parts / f"{wban}.parquet")
            errs = st = None
            gc.collect()
            pk, fr = sampler.peak_gb(), free_gb()
            if not SMOKE:
                runlog(f"e7b_deep station {wban}", time.time() - ts, "station done",
                       f"peak RSS {pk:.2f} GB; free RAM after {fr:.2f} GB; paused {waited:.0f} s before start")
            print(f"{wban} done peak {pk:.2f} GB free {fr:.2f} GB", flush=True)
            if SMOKE:
                break
        E = [pd.read_parquet(f) for f in sorted(parts.glob("*.parquet"))]
        e7 = ROOT / "results/e7_compare" / f"_parts_{tag}_nodeep"
        if not SMOKE and e7.exists():
            E += [pd.read_parquet(f) for f in sorted(e7.glob("*.parquet"))]
        E = pd.concat(E, ignore_index=True)
        sig4(summarize(E, ["role", "method", "causal"]).sort_values(["role", "rmse"])).to_csv(
            run.dir / "recon_overall.csv", index=False)
        sig4(summarize(E, ["role", "method", "gap"])).to_csv(run.dir / "recon_by_gap.csv", index=False)
        sig4(summarize(E, ["role", "wban", "method"])).to_csv(run.dir / "recon_by_station.csv", index=False)
        o = summarize(E, ["role", "method"])
        print(o.sort_values(["role", "rmse"]).round(5).to_string())
        run.note = "; ".join(f"{r.role} {r.method} RMSE {r.rmse:.4f}" for r in o.itertuples()
                             if r.method in ("saits", "brits", "lgbm_delta"))


if __name__ == "__main__":
    main()
