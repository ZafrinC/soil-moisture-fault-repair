"""B11 part B3: re-freeze revision 3 = revision 2 + reconstructors.b11_variants (nothing else changes).

Usage: python -m experiments.write_frozen_r3

Reads config/frozen.yaml (must be revision 2 and match frozen.sha256), archives it in config/history/, adds the
B11 reconstructor variants selected on development data only (results/b11_variants_dev/latest/selected.json),
writes the new frozen.yaml + frozen.sha256 and asserts that every revision-2 key is unchanged.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
from datetime import datetime

import yaml

from experiments.common import ROOT, require_frozen

REASON = ("Re-freeze 3: B11 reconstructor variants (RF/LightGBM x absolute/delta on identical features, ARX(p), "
          "causal Kalman filter) selected on development data only, for the anchoring ablation and extra baselines; "
          "no earlier setting changed")


def main() -> None:
    F2 = require_frozen()
    if int(F2.get("revision", 0)) != 2:
        sys.exit(f"expected frozen revision 2, found {F2.get('revision')}; refusing")
    d = ROOT / "results/b11_variants_dev/latest"
    sel = json.loads((d / "selected.json").read_text())["selected"]
    out = ROOT / "config/frozen.yaml"
    oh = hashlib.sha256(out.read_bytes()).hexdigest()
    hist = ROOT / "config/history"
    shutil.copy2(out, hist / f"frozen_r2_{oh[:12]}.yaml")
    shutil.copy2(ROOT / "config/frozen.sha256", hist / f"frozen_r2_{oh[:12]}.sha256")
    F3 = copy.deepcopy(F2)
    now = f"{datetime.now():%Y-%m-%d %H:%M}"
    F3["revision"] = 3
    F3["revision_history"] = F2["revision_history"] + [{"revision": 3, "replaces_sha256": oh, "reason": REASON, "at": now}]
    F3["source_runs"]["b11_variants_dev"] = (d / "RUN.txt").read_text().strip()
    assert sel["lgbm_delta"] == dict(F2["reconstructors"]["lgbm_delta"])
    F3["reconstructors"]["b11_variants"] = {
        "selected_on": "development stations, tune year 2022, gap blocks 3-48 h, seeds 11 and 23, min RMSE",
        "features": "identical to lgbm_delta (features/build.py LGBM_FEATURES) for every tree variant",
        "lgbm_abs": sel["lgbm_abs"], "rf_abs": sel["rf_abs"], "rf_delta": sel["rf_delta"],
        "lgbm_delta": "= reconstructors.lgbm_delta (unchanged)",
        "arx": sel["arx"], "kalman_filter": sel["kalman_filter"]}
    a = copy.deepcopy({k: v for k, v in F3.items() if k not in ("revision", "revision_history", "source_runs", "frozen_at_r3")})
    del a["reconstructors"]["b11_variants"]
    b = {k: v for k, v in F2.items() if k not in ("revision", "revision_history", "source_runs")}
    assert a == b, "revision-2 settings changed"
    F3["frozen_at_r3"] = now
    out.write_text(yaml.safe_dump(F3, sort_keys=False))
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    (ROOT / "config/frozen.sha256").write_text(f"{h}  frozen.yaml\n")
    assert require_frozen()["revision"] == 3
    print(h)


if __name__ == "__main__":
    main()
