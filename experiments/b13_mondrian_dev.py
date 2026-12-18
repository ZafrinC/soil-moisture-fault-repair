"""B13 1.1: alarm-conditional (Mondrian) repair-interval arm, calibrated on DEVELOPMENT data only.

# ROLE: tuning

Usage: python -m experiments.b13_mondrian_dev

Calibration data: the 5 development stations, calibrate split (2023-01-01 to 2023-06-30, first 24 h of the segment
not used), with faults from the TUNING family (faults/train_family.py; 12 h windows, ~10% of eligible hours, one
type per window) injected with the five tuning placement seeds (rng [seed, station index, 13]). The frozen hybrid-v2
detector and the frozen gate run online exactly as in deployment (experiments.pipeline.Segment / policies).
Groups (Mondrian taxonomy):
  g0 = non-alarmed hours: frozen ACI interval, unchanged.
  g1 = alarmed hours. Calibration rows = alarmed hours the frozen gate REPAIRS, with clean truth available.
       Score = |truth - yhat| / s(g, w) (s = the frozen gap/rain residual scale). Static finite-sample (1 - alpha)
       quantile, alpha = 0.10 (ACI cannot update on alarmed hours: truth is unknown in deployment).
       Split by anchor age (g <= 6 h, g > 6 h) when both subgroups have >= MIN_ROWS rows; otherwise one g1 quantile.
Outputs: results/b13_mondrian_dev/<ts>/{calibration_rows.csv (counts), selected.json, scores.parquet}.
Not frozen by this script (experiments.write_frozen_r4 freezes it).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from experiments.common import Run, require_frozen
from experiments.e4_faults import gate_params
from experiments.heldout import dev_stations
from experiments.pipeline import Context, Segment, policies
from faults import train_family as TF
from faults.placement import place_windows
from intervals.aci import split_q
from intervals.scale import scale_at
from policy.gate import REPAIR

MIN_ROWS = 1000
AGE_SPLIT = 6
WARMUP = 24


def main() -> None:
    F = require_frozen()
    alpha = F["intervals"]["alpha"]
    seeds = F["data"]["seeds"]["fault_tune"]
    with Run("b13_mondrian_dev", "python -m experiments.b13_mondrian_dev") as run:
        t0 = time.time()
        dev = dev_stations()
        ctx = Context(F, dev, with_cqr=False)
        gate, risk = gate_params(F)
        rows = []
        for k, st in enumerate(dev):
            idx = np.flatnonzero(st.split == "calibrate")
            lo, hi = int(idx.min()), int(idx.max()) + 1
            cand = np.zeros(len(st.y), bool)
            cand[lo + WARMUP:hi] = True
            for seed in seeds:
                rng = np.random.default_rng([seed, k, 13])
                win = place_windows(st.eligible, cand & (st.split == "calibrate"), [TF.DEFAULT_LEN], rng)
                yobs, lab, _ = TF.inject(st.y, win, rng)
                seg = Segment(ctx, st.wban, st.df, yobs, lo, hi, gamma_int=F["intervals"]["aci_gamma_int"])
                _, status = policies(seg, gate, risk)["gated_lgbm_aci"]
                pos = np.arange(lo, hi)
                g = seg.gap
                s = scale_at(ctx.scale, g, seg.wet[lo:hi])
                truth = st.y[lo:hi]
                ok = (pos >= lo + WARMUP) & st.eligible[lo:hi] & np.isfinite(truth) & np.isfinite(seg.yhat)
                rows.append(pd.DataFrame({"wban": st.wban, "seed": seed, "fault": lab[lo:hi] > 0, "alarm": seg.alarm,
                                          "repaired": status == REPAIR, "gap": g, "ok": ok,
                                          "score": np.abs(truth - seg.yhat) / s}))
            print(f"{st.wban} done ({time.time()-t0:.0f}s)", flush=True)
        D = pd.concat(rows, ignore_index=True)
        D.to_parquet(run.dir / "scores.parquet")
        cal = D[D.ok & D.alarm & D.repaired]
        young, old = cal[cal.gap <= AGE_SPLIT], cal[cal.gap > AGE_SPLIT]
        counts = pd.DataFrame([
            {"group": "g0 non-alarmed (frozen ACI)", "rows": int((D.ok & ~D.alarm).sum())},
            {"group": "g1 alarmed + repaired (calibration)", "rows": len(cal),
             "of_which_true_fault": int(cal.fault.sum()), "of_which_false_alarm": int((~cal.fault).sum())},
            {"group": f"g1 anchor age <= {AGE_SPLIT} h", "rows": len(young)},
            {"group": f"g1 anchor age > {AGE_SPLIT} h", "rows": len(old)},
            {"group": "alarmed, abstained (not used)", "rows": int((D.ok & D.alarm & ~D.repaired).sum())}])
        counts.to_csv(run.dir / "calibration_rows.csv", index=False)
        split = len(young) >= MIN_ROWS and len(old) >= MIN_ROWS
        sel = {"alpha": alpha, "split_by_anchor_age": split, "age_split_h": AGE_SPLIT, "min_rows": MIN_ROWS,
               "q_all": split_q(cal.score.to_numpy(), alpha), "n_all": len(cal)}
        if split:
            sel.update({"q_age_le": split_q(young.score.to_numpy(), alpha), "n_age_le": len(young),
                        "q_age_gt": split_q(old.score.to_numpy(), alpha), "n_age_gt": len(old)})
        sel["frozen_aci_static_q"] = split_q(ctx.cal_scores, alpha)
        (run.dir / "selected.json").write_text(json.dumps(sel, indent=2))
        print(counts.to_string()); print(json.dumps(sel, indent=2))
        run.note = json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in sel.items()})


if __name__ == "__main__":
    main()
