"""B13 1.1: re-freeze revision 4 = revision 3 + intervals.mondrian_alarm (nothing else changes).

Usage: python -m experiments.write_frozen_r4

Reads config/frozen.yaml (must be revision 3 and match frozen.sha256), archives it in config/history/, adds the
alarm-conditional (Mondrian) repair-interval arm calibrated on development data only
(results/b13_mondrian_dev/latest/selected.json), writes the new frozen.yaml + frozen.sha256 and asserts that every
revision-3 key is unchanged. Must be committed BEFORE any held-out or fresh scoring of the arm.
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

REASON = ("Re-freeze 4: alarm-conditional (Mondrian) repair-interval arm, static split conformal on alarmed hours "
          "(anchor age <= 6 h / > 6 h), calibrated on development stations (calibrate split, tuning-family faults, "
          "frozen hybrid-v2 alarms and gate); evaluation arm only; no earlier setting changed")


def main() -> None:
    F3 = require_frozen()
    if int(F3.get("revision", 0)) != 3:
        sys.exit(f"expected frozen revision 3, found {F3.get('revision')}; refusing")
    d = ROOT / "results/b13_mondrian_dev/latest"
    sel = json.loads((d / "selected.json").read_text())
    out = ROOT / "config/frozen.yaml"
    oh = hashlib.sha256(out.read_bytes()).hexdigest()
    hist = ROOT / "config/history"
    shutil.copy2(out, hist / f"frozen_r3_{oh[:12]}.yaml")
    shutil.copy2(ROOT / "config/frozen.sha256", hist / f"frozen_r3_{oh[:12]}.sha256")
    F4 = copy.deepcopy(F3)
    now = f"{datetime.now():%Y-%m-%d %H:%M}"
    F4["revision"] = 4
    F4["revision_history"] = F3["revision_history"] + [{"revision": 4, "replaces_sha256": oh, "reason": REASON, "at": now}]
    F4["source_runs"]["b13_mondrian_dev"] = (d / "RUN.txt").read_text().strip()
    assert abs(sel["alpha"] - F3["intervals"]["alpha"]) < 1e-12
    arm = {"calibrated_on": "development stations, calibrate split 2023-01..06, tuning-family faults (seeds "
                            "11/23/37/41/53), frozen hybrid-v2 alarms; rows = alarmed hours the frozen gate repairs",
           "score": "|truth - yhat| / s(gap, wet) (frozen residual scale)",
           "alpha": sel["alpha"], "applies_to": "alarmed hours (non-alarmed hours keep the frozen ACI interval)",
           "split_by_anchor_age": bool(sel["split_by_anchor_age"]), "age_split_h": int(sel["age_split_h"]),
           "q_all": float(sel["q_all"]), "n_all": int(sel["n_all"])}
    if sel["split_by_anchor_age"]:
        arm.update({"q_age_le": float(sel["q_age_le"]), "n_age_le": int(sel["n_age_le"]),
                    "q_age_gt": float(sel["q_age_gt"]), "n_age_gt": int(sel["n_age_gt"])})
    F4["intervals"]["mondrian_alarm"] = arm
    a = copy.deepcopy({k: v for k, v in F4.items() if k not in ("revision", "revision_history", "source_runs", "frozen_at_r4")})
    del a["intervals"]["mondrian_alarm"]
    b = {k: v for k, v in F3.items() if k not in ("revision", "revision_history", "source_runs")}
    assert a == b, "revision-3 settings changed"
    assert {k: v for k, v in F4["source_runs"].items() if k != "b13_mondrian_dev"} == F3["source_runs"]
    F4["frozen_at_r4"] = now
    out.write_text(yaml.safe_dump(F4, sort_keys=False))
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    (ROOT / "config/frozen.sha256").write_text(f"{h}  frozen.yaml\n")
    assert require_frozen()["revision"] == 4
    print(h)


if __name__ == "__main__":
    main()
