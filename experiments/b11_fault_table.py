"""B11 A5 (M4): fault-generator table written from the code (documentation; no model, no scoring).

Usage: python -m experiments.b11_fault_table

Rows: every tuning-family type (faults/train_family.py), every test-family type (faults/test_family.py), every
input-fault type (faults/input_faults.py), and protocol rows (placement / overlap, labels, auxiliary corruption,
seeds and aggregation). Constants are read from the modules; empirical frequency shares are counted from the
actual injections: tuning family re-placed exactly as experiments/e_detect_dev.py does (development tune year,
seeds 11, 23, 37, 41, 53), test family from results/e4_faults/latest/masks.parquet (held-out stations, seeds
101..505), input faults from results/e5_input_faults/latest/masks.parquet.
Output: results/b11_fault_table/<ts>/fault_table.csv (+ latest), also copied to results/b11/fault_table.csv.
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from experiments.common import ROOT, Run
from experiments.e_recon_dev import CFG, load_dev
from faults import input_faults as IF
from faults import severity as SV
from faults import test_family as XF
from faults import train_family as TF
from faults.placement import place_windows

EQ_TRAIN = {
    "drift": ("y_t + (D/L) * j, j = 1..L, D = U(0.005, 0.06) * (L/12) * sign", "|D| 0.005-0.06 m3/m3 per 12 h"),
    "noise": ("y_t + N(0, sigma^2), sigma = U(0.01, 0.03)", "sigma 0.01-0.03 m3/m3"),
    "spike": ("y_s + A * sign at the first window hour only, A = U(0.05, 0.10)", "|A| 0.05-0.10 m3/m3 (1 h)"),
    "stuck": ("y_t = y_s (value at window start) for the window", "-"),
    "gap": ("y_t = missing (NaN) for the window", "-"),
}
EQ_TEST = {
    "exp_drift": ("y_t + A (exp(3j/L) - 1)/(exp(3) - 1), j = 1..L", "|A| = U(0.01, 0.08) m3/m3, random sign"),
    "offset": ("y_t + b (persists to window end)", "|b| = U(0.02, 0.08) m3/m3, random sign"),
    "gain": ("g * y_t", "g = U(0.7, 0.9) or U(1.1, 1.3) (equal odds)"),
    "saturation": ("min(y_t, P_q), P_q = q-th percentile of eligible SM5 in the 30 days before the window",
                   "q = U(0.5, 0.8)"),
    "dropout": ("a random fraction f of the window's hours set missing", "f = U(0.3, 0.6)"),
    "rain_coincident": ("exp_drift, offset or gain (equal odds) starting 0-3 h after a rain hour (>= 0.5 mm/h)",
                        "as the base type"),
    "correlated": ("exp_drift, offset or gain (equal odds) applied to SM5 AND identically to SM10 "
                   "(additive change copied; gain ratio copied)", "as the base type"),
    "stuck_last_24": ("y_t = last finite reading before the window", "-"),
    "stuck_last_48": ("y_t = last finite reading before the window", "-"),
    "stuck_jitter": ("y_t = last finite reading before the window + 0.001 * U{-1, 0, +1} each hour",
                     "jitter = one USCRN resolution step (0.001 m3/m3)"),
    "stuck_constant": ("y_t = c", "c = U(0.02, 0.50) m3/m3"),
}
EQ_INPUT = {
    "sm10_stuck": ("SOIL_MOISTURE_10 held at the window-start value", "-"),
    "sm10_drift": ("SOIL_MOISTURE_10 + linear ramp 0 -> D over the window", "|D| = U(0.02, 0.06) m3/m3"),
    "rain_zero": ("P_CALC = 0 (blocked gauge)", "-"),
    "rain_false": ("P_CALC + R/k on the first k hours, k = U{1, 2, 3}", "R = U(2, 10) mm"),
    "tair_bias": ("T_HR_AVG + b", "|b| = U(2, 5) degC"),
}


def tuning_shares():
    dev = load_dev()
    rows = []
    for seed in CFG["seeds"]["fault_tune"]:
        for k, st in enumerate(dev):
            rng = np.random.default_rng([seed, k, 7])               # identical to e_detect_dev.Case
            win = place_windows(st.eligible, st.split == "tune", [TF.DEFAULT_LEN], rng)
            _, lab, recs = TF.inject(st.y, win, rng)
            for r in recs:
                rows.append({"type": r["type"], "hours": r["length"]})
    d = pd.DataFrame(rows)
    return d.groupby("type").agg(windows=("type", "size"), hours=("hours", "sum"))


def main() -> None:
    with Run("b11_fault_table", "python -m experiments.b11_fault_table") as run:
        out = []
        ts = tuning_shares()
        for t in TF.TYPES:
            eq, amp = EQ_TRAIN[t]
            out.append({"family": "tuning (faults/train_family.py; development tune year only)", "type": t,
                        "injection_equation": eq, "amplitude_range": amp,
                        "duration": f"{TF.DEFAULT_LEN} h (fixed)",
                        "severity_levels": "; ".join(f"{v:g}" for v in SV.LEVELS.get(t, [])) or "-",
                        "type_draw": f"uniform over {len(TF.TYPES)} types per window",
                        "share_windows": ts.loc[t, "windows"] / ts.windows.sum(),
                        "share_fault_hours": ts.loc[t, "hours"] / ts.hours.sum(),
                        "label_rule": "every window hour labeled faulty (drift/noise/stuck/gap); spike: changed hour"})
        M = pd.read_parquet(ROOT / "results/e4_faults/latest/masks.parquet")
        stab = pd.read_csv(ROOT / "results/e1/latest/stations.csv", dtype={"wban": str})
        M = M[M.wban.isin(stab.loc[stab.role == "heldout", "wban"])]
        sh = M.groupby("type").agg(windows=("type", "size"), hours=("altered_h", "sum"), mean_len=("length_h", "mean"))
        for t in XF.TYPES:
            eq, amp = EQ_TEST[t]
            dur = f"{XF.FIXED_LEN[t]} h (fixed)" if t in XF.FIXED_LEN else \
                "U{" + ", ".join(map(str, XF.LENGTHS)) + "} h"
            out.append({"family": "test (faults/test_family.py; scoring only, never imported by tuning code)",
                        "type": t, "injection_equation": eq, "amplitude_range": amp,
                        "duration": dur + f"; realised mean {sh.loc[t, 'mean_len']:.1f} h",
                        "severity_levels": "; ".join(f"{v:g}" for v in SV.LEVELS.get(t, [])) or
                        ("as base type" if t in ("rain_coincident", "correlated") else "-"),
                        "type_draw": f"uniform over {len(XF.TYPES)} types per window",
                        "share_windows": sh.loc[t, "windows"] / sh.windows.sum(),
                        "share_fault_hours": sh.loc[t, "hours"] / sh.hours.sum(),
                        "label_rule": "SM5 hours whose value actually changed (|change| > 1e-6) or became missing"})
        Mi = pd.read_parquet(ROOT / "results/e5_input_faults/latest/masks.parquet")
        tcol = "type" if "type" in Mi else Mi.columns[-1]
        si = Mi.groupby(tcol).size()
        for t in IF.TYPES:
            eq, amp = EQ_INPUT[t]
            out.append({"family": "input faults (faults/input_faults.py; E5 only)", "type": t,
                        "injection_equation": eq + " on the raw column, so every derived feature sees it",
                        "amplitude_range": amp, "duration": "U{" + ", ".join(map(str, IF.LENGTHS)) + "} h",
                        "severity_levels": "-", "type_draw": f"uniform over {len(IF.TYPES)} types per window",
                        "share_windows": si.get(t, np.nan) / si.sum(), "share_fault_hours": np.nan,
                        "label_rule": "input hours labeled by type; SM5 alarms there are false alarms (input_only)"})
        proto = [
            ("placement / overlap", "Windows placed at random start hours inside scored hours until ~10% of eligible "
             "scored hours are covered (faults/placement.py; test_family.place). Windows never overlap, each needs "
             ">= 24 consecutive eligible hours before it, and those 24 h are reserved (no other window inside them). "
             "Prevalence (B11 part C) changes only the 10% target."),
            ("auxiliary inputs", "Test family: only 'correlated' alters SM10 (same change as SM5). Rain, air temperature, "
             "solar, RH and soil temperature are never altered by the SM5 families. E5 corrupts SM10, P_CALC or "
             "T_HR_AVG (table rows above) with or without SM5 test faults (all test types except 'correlated')."),
            ("severity grid", f"faults/severity.py: durations {SV.DURATIONS} h x 4 magnitude levels per type; one type "
             "at a time, seed 101, held-out stations (E4 --severity)."),
            ("seeds", "Tuning family: seeds 11, 23 select settings, 37, 41, 53 report (development tune year 2022). "
             "Test family: seeds 101, 202, 303, 404, 505 on each of the 9 two-month test windows per station; rng = "
             "default_rng([seed, station index, window])."),
            ("aggregation", "Detection counts (TP/FN per type, FP, clean hours) and repair errors are pooled over all "
             "seeds, windows and stations of a set before computing rates; per-station tables pool seeds and windows; "
             "Wilcoxon tests use one pooled value per station; per-seed SD (B11 A3) pools stations and windows per seed."),
        ]
        for k, v in proto:
            out.append({"family": "protocol", "type": k, "injection_equation": v})
        T = pd.DataFrame(out)
        for c in ("share_windows", "share_fault_hours"):
            T[c] = T[c].map(lambda v: float(f"{v:.4g}") if pd.notna(v) else v)
        T.to_csv(run.dir / "fault_table.csv", index=False)
        (ROOT / "results/b11").mkdir(parents=True, exist_ok=True)
        shutil.copy2(run.dir / "fault_table.csv", ROOT / "results/b11/fault_table.csv")
        print(T[["family", "type", "share_windows", "share_fault_hours"]].to_string())
        run.note = f"{len(T)} rows"


if __name__ == "__main__":
    main()
