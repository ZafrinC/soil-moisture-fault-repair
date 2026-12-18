"""B13 1.6: hybrid-v3 false-alarm rate on the DEVELOPMENT stations, on the same basis as Table III "Dev FAR"
(E4: 9 test windows, test fault family, test seeds {101,...,505}, same k_station -> identical injections).

Usage: python -m experiments.b13_v3_dev
Evaluation only (no fitting/selection). Validation: the hybrid-v2 row must reproduce E4's development FAR
(results/e4_faults/latest/detection_overall.csv, role dev); the script asserts the fp/clean counts match.
Outputs (results/b13_v3_dev/<ts>/): detection_overall.csv, detection_by_station.csv
"""
from __future__ import annotations

import time

import pandas as pd

from experiments.b10_score import e4_station
from experiments.common import ROOT, Run, require_frozen
from experiments.e4_faults import gate_params
from experiments.e_recon_dev import sig4
from experiments.heldout import dev_stations, load_station, station_table
from experiments.pipeline import Context, finalize


def main() -> None:
    F = require_frozen()
    with Run("b13_v3_dev", "python -m experiments.b13_v3_dev") as run:
        t0 = time.time()
        ctx = Context(F, dev_stations(), with_cqr=False)
        gate, risk = gate_params(F)
        gint = F["intervals"]["aci_gamma_int"]
        t = station_table().reset_index(drop=True)
        t["k"] = t.index
        rows, types = [], None
        for r in t[t.role == "dev"].itertuples():
            st = load_station(r.wban)
            det, _, types = e4_station(ctx, F, st, "dev", int(r.k), gate, risk, gint)
            rows.extend(det)
            print(f"{r.wban} done ({time.time()-t0:.0f}s)", flush=True)
        D = pd.DataFrame(rows)
        out = []
        for keys, d in D.groupby(["detector"]):
            out.append({"role": "dev", "detector": keys[0], **finalize(list(d.counts), types)})
        DO = pd.DataFrame(out)
        DS = pd.DataFrame([{"wban": w, "detector": k, **finalize(list(d.counts), types)}
                           for (w, k), d in D.groupby(["wban", "detector"])])
        DO["stations_far_gt_5pct"] = [int((DS[DS.detector == k].far > 0.05).sum()) for k in DO.detector]
        E4 = pd.read_csv(ROOT / "results/e4_faults/latest/detection_overall.csv")
        e4v2 = E4[(E4.role == "dev") & (E4.detector == "hybrid_v2")].iloc[0]
        mine = DO[DO.detector == "hybrid_v2"].iloc[0]
        assert int(mine.fp) == int(e4v2.fp) and int(mine.clean_hours) == int(e4v2.clean_hours), \
            (mine.fp, e4v2.fp, mine.clean_hours, e4v2.clean_hours)
        cols = ["role", "detector", "far", "precision", "recall", "f1", "macro_f1", "stations_far_gt_5pct", "fp",
                "clean_hours"]
        sig4(DO[cols].copy()).to_csv(run.dir / "detection_overall.csv", index=False)
        sig4(DS[["wban", "detector", "far", "f1", "fp", "clean_hours"]].copy()).to_csv(
            run.dir / "detection_by_station.csv", index=False)
        print(DO[cols].to_string())
        v3 = DO[DO.detector == "hybrid_v3"].iloc[0]
        run.note = f"dev FAR v2 {mine.far:.5f} (E4 reproduced) v3 {v3.far:.5f}; fp v2 {mine.fp} v3 {v3.fp}"


if __name__ == "__main__":
    main()
