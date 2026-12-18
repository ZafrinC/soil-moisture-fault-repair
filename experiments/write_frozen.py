"""Write config/frozen.yaml + config/frozen.sha256 from the development selections.

Usage: python -m experiments.write_frozen
Refuses unless results/e_detect_dev_v2/latest/decision.json says pass (the B3 decision rule),
results/e_policy_dev/latest/selected.json exists, and config/frozen.yaml does not exist yet.
Every value comes from a development-only run. build(policy=False) gives the provisional dict
used by the development policy tuning (experiments/e_policy_dev.py).
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime

import yaml

from experiments.common import ROOT


def load(p):
    return json.loads((ROOT / p).read_text())


def clean(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def build(policy: bool = True) -> dict:
    b2 = load("results/e_recon_dev/latest/selected.json")
    v1 = load("results/e_detect_dev/latest/selected.json")
    v2 = load("results/e_detect_dev_v2/latest/selected.json")
    base = yaml.safe_load((ROOT / "config/base.yaml").read_text())
    exps = ("e_recon_dev", "e_detect_dev", "e_detect_dev_v2") + (("e_policy_dev",) if policy else ())
    runs = {e: (ROOT / f"results/{e}/latest/RUN.txt").read_text().strip().splitlines()[0] for e in exps}
    F = {
        "frozen_at": f"{datetime.now():%Y-%m-%d %H:%M}",
        "source_runs": runs,
        "data": {k: base[k] for k in ("data", "eligibility", "splits", "seeds")},
        "stations": base["stations"]["approved"],
        "reconstructors": {
            "lgbm_delta": b2["lgbm_delta"], "lgbm_edge": b2["lgbm_edge"],
            "rf_nolag": {"n_estimators": 200, "min_samples_leaf": 5},
            "knn": {"k": 5}, "saits": {"n_layers": 2, "d_model": 64, "epochs": 30, "window": 96},
            "brits": {"hidden": 64, "epochs": 30, "window": 96}, "model_seed": 42,
        },
        "residual_scale": {"gmax": 72, "wet_mm_6h": 0.2, "fit_on": "development calibrate split"},
        "detectors": {
            "rules": {"max_step": 0.01, "const_run": 9},
            "crossdepth": clean(v1["crossdepth"]),
            "flagit_like": clean(v1["flagit_like"]),
            "iforest": clean(v1["iforest"]),
            "lstm_ae": clean(v1["lstm_ae"]) | {"seq": 24, "hidden": 32, "epochs": 5},
            "cusum": clean(v1["cusum"]),
            "hybrid_v1_failed": clean(v1["hybrid"]),
            "drift_cusum": clean(v2["drift_cusum"]),
            "hybrid": clean(v2["hybrid_v2"]),
            "far_max": 0.05,
        },
        "intervals": {
            "alpha": v2["hybrid_v2"]["alpha"],
            "aci_gamma": v2["hybrid_v2"]["gamma"],
            "aci_gamma_grid": [0.001, 0.005, 0.01, 0.05],
            "cqr_quantiles": [0.05, 0.95],
            "local_recal_days": [3, 7, 14],
            "weighted_cp": {"classifier": "logistic regression", "C": 1.0, "weight_clip": 50.0},
        },
    }
    if policy:
        pol = load("results/e_policy_dev/latest/selected.json")
        F["intervals"]["aci_gamma_int"] = pol["aci_gamma_int"]
        F["policy"] = {"gate": pol["gate"], "risk_aware": pol["risk_aware"],
                       "review_burden_max": 0.05, "normal_mae_max": 0.005}
    return F


def main():
    import argparse
    import shutil
    ap = argparse.ArgumentParser()
    ap.add_argument("--refreeze", help="reason; archives the current frozen.yaml in config/history/ first")
    args = ap.parse_args()
    out = ROOT / "config/frozen.yaml"
    revision, history = 0, []
    if out.exists():
        if not args.refreeze:
            sys.exit("config/frozen.yaml already exists; refusing to overwrite (use --refreeze REASON)")
        old = yaml.safe_load(out.read_text())
        revision = int(old.get("revision", 0)) + 1
        history = old.get("revision_history", [])
        oh = hashlib.sha256(out.read_bytes()).hexdigest()
        hist = ROOT / "config/history"
        hist.mkdir(exist_ok=True)
        shutil.copy2(out, hist / f"frozen_r{revision - 1}_{oh[:12]}.yaml")
        shutil.copy2(ROOT / "config/frozen.sha256", hist / f"frozen_r{revision - 1}_{oh[:12]}.sha256")
        history = history + [{"revision": revision, "replaces_sha256": oh, "reason": args.refreeze,
                              "at": f"{datetime.now():%Y-%m-%d %H:%M}"}]
    dec = load("results/e_detect_dev_v2/latest/decision.json")
    if not dec["pass"]:
        sys.exit("B3 decision rule not met; not freezing")
    F = build(policy=True)
    F = {"revision": revision, "revision_history": history, **F}
    text = yaml.safe_dump(F, sort_keys=False)
    out.write_text(text)
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    (ROOT / "config/frozen.sha256").write_text(f"{h}  frozen.yaml\n")
    print(h)


if __name__ == "__main__":
    main()
