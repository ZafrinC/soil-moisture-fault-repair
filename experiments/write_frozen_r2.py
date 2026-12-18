"""B10 step 3: re-freeze revision 2 = revision 1 + detectors.hybrid_v3 (nothing else changes).

Usage: python -m experiments.write_frozen_r2

Reads the current config/frozen.yaml (must be revision 1 and match frozen.sha256), archives it in
config/history/, adds detectors.hybrid_v3 from results/e_detect_dev_v3/latest/selected.json (selected on
development data only), and writes the new frozen.yaml + frozen.sha256. Checks that every revision-1 key
is unchanged.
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

REASON = ("Re-freeze 2: hybrid-v3 selected on development data only, motivated by the held-out false-alarm "
          "diagnosis; validated on a fresh station set")


def main() -> None:
    F1 = require_frozen()
    if int(F1.get("revision", 0)) != 1:
        sys.exit(f"expected frozen revision 1, found {F1.get('revision')}; refusing")
    sel = json.loads((ROOT / "results/e_detect_dev_v3/latest/selected.json").read_text())["hybrid_v3"]
    if not sel["_feasible_on_tune"]:
        sys.exit("hybrid-v3 selection is not feasible on the development tune seeds; not freezing")
    out = ROOT / "config/frozen.yaml"
    oh = hashlib.sha256(out.read_bytes()).hexdigest()
    hist = ROOT / "config/history"
    hist.mkdir(exist_ok=True)
    shutil.copy2(out, hist / f"frozen_r1_{oh[:12]}.yaml")
    shutil.copy2(ROOT / "config/frozen.sha256", hist / f"frozen_r1_{oh[:12]}.sha256")
    F2 = copy.deepcopy(F1)
    now = f"{datetime.now():%Y-%m-%d %H:%M}"
    F2["revision"] = 2
    F2["revision_history"] = F1["revision_history"] + [{"revision": 2, "replaces_sha256": oh, "reason": REASON,
                                                         "at": now}]
    F2["source_runs"]["e_detect_dev_v3"] = (ROOT / "results/e_detect_dev_v3/latest/RUN.txt").read_text().strip()
    h2 = F1["detectors"]["hybrid"]
    F2["detectors"]["hybrid_v3"] = {
        "base": "detectors.hybrid (hybrid-v2), all other settings identical",
        "flagit_tau_rel": sel["flagit_tau_rel"], "flagit_delta_abs": sel["flagit_delta_abs"],
        "flagit_plateau_h": sel["flagit_plateau_h"],
        "selected_on": "development stations, tune 2022, tuning fault family, seeds 11 and 23; "
                       "rule: max macro-F1 s.t. FAR <= 5% at every development station",
        "grid": {"flagit_delta_abs": [0.003, 0.005, 0.01], "flagit_plateau_h": [9, 12, 18, 24]},
        "_tune_macro_f1": sel["_tune_macro_f1"], "_tune_max_station_far": sel["_tune_max_station_far"],
    }
    assert h2["flagit_tau_jump"] == sel["flagit_tau_rel"]
    # nothing else changed
    a = {k: v for k, v in F2.items() if k not in ("revision", "revision_history", "source_runs", "frozen_at")}
    b = {k: v for k, v in F1.items() if k not in ("revision", "revision_history", "source_runs", "frozen_at")}
    a = copy.deepcopy(a)
    del a["detectors"]["hybrid_v3"]
    assert a == b, "revision-1 settings changed"
    F2["frozen_at_r2"] = now
    out.write_text(yaml.safe_dump(F2, sort_keys=False))
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    (ROOT / "config/frozen.sha256").write_text(f"{h}  frozen.yaml\n")
    F3 = require_frozen()
    assert F3["detectors"]["hybrid_v3"]["flagit_delta_abs"] == sel["flagit_delta_abs"]
    print(h)


if __name__ == "__main__":
    main()
