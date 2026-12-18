"""B3 diagnostic: where do the selected hybrid's false alarms come from?

Usage: python -m experiments.e_detect_dev_diag --low-priority
Re-runs the B3-selected hybrid and rules on the REPORT seeds (37, 41, 53) and writes
false-alarm rates by station and the share of false alarms raised by each component
(rules, CUSUM, cross-depth, ACI exceedance). Output: results/e_detect_dev_diag/<ts>/.
"""
import sys

if "--low-priority" in sys.argv:
    from experiments.common import low_priority
    low_priority(2)

import json

import numpy as np
import pandas as pd

from detectors.crossdepth import crossdepth
from detectors.hybrid import HybridConfig, run_online
from experiments import e_detect_dev as D
from experiments.common import ROOT, Run
from experiments.e_recon_dev import load_dev, sig4
from intervals.scale import calibration_residuals, fit_scale, scale_at
from models import reconstructors as R


def main():
    with Run("e_detect_dev_diag", "python -m experiments.e_detect_dev_diag --low-priority") as run:
        sel = json.loads((ROOT / "results/e_detect_dev/latest/selected.json").read_text())
        hb = sel["hybrid"]
        b2 = json.loads((ROOT / "results/e_recon_dev_interim/latest/selected.json").read_text())
        st = load_dev()
        m = R.LGBMDelta(**b2["lgbm_delta"]).fit(st)
        res = calibration_residuals(m, st)
        s = fit_scale(res)
        cal = (res.r.abs() / scale_at(s, res.g, res.wet)).to_numpy()
        cfg = HybridConfig(k=hb["k"], h=hb["h"], m=hb["m"], gamma=hb["gamma"], alpha=hb["alpha"], t_reset=hb["t_reset"])
        rows = []
        for seed in D.REPORT_SEEDS:
            for k, x in enumerate(st):
                c = D.Case(x, seed, k, m, s)
                cross = crossdepth(c.yobs, c.sm10, c.rain6, hb["thr1"], hb["thr6"] or np.inf)
                o = run_online(c.pred, c.p1, c.lo, c.hi, s, cal, cfg, c.rules, cross, c.a0, c.wet)
                sl = slice(c.lo, c.hi)
                clean = c.score_mask[sl] & (c.lab[sl] == 0)
                fa = o["alarm"] & clean
                comp = o["components"][fa]
                wet = c.wet[sl][clean]
                rows.append({"seed": seed, "wban": x.wban, "clean_hours": int(clean.sum()),
                             "hybrid_far": fa.sum() / clean.sum(), "rules_far": (c.rules[sl] & clean).sum() / clean.sum(),
                             "fa_rules": comp[:, 0].sum(), "fa_cusum": comp[:, 1].sum(), "fa_cross": comp[:, 2].sum(),
                             "fa_aci": comp[:, 3].sum(), "fa_residual_only": int((~comp[:, 0] & ~comp[:, 2]).sum()),
                             "fa_total": int(fa.sum()), "wet_share_clean": wet.mean(),
                             "wet_share_fa": c.wet[sl][fa].mean() if fa.any() else np.nan})
        d = pd.DataFrame(rows)
        sig4(d.copy()).to_csv(run.dir / "by_station_seed.csv", index=False)
        g = d.groupby("wban").sum(numeric_only=True)
        st_tab = pd.DataFrame({"hybrid_far": g.fa_total / g.clean_hours,
                               "rules_far": (d.rules_far * d.clean_hours).groupby(d.wban).sum() / g.clean_hours,
                               "share_fa_residual_only": g.fa_residual_only / g.fa_total}).reset_index()
        sig4(st_tab).to_csv(run.dir / "by_station.csv", index=False)
        tot = d.sum(numeric_only=True)
        summ = {"hybrid_far": tot.fa_total / tot.clean_hours,
                "share_fa_with_rules": tot.fa_rules / tot.fa_total, "share_fa_with_cusum": tot.fa_cusum / tot.fa_total,
                "share_fa_with_cross": tot.fa_cross / tot.fa_total, "share_fa_with_aci": tot.fa_aci / tot.fa_total,
                "share_fa_residual_only": tot.fa_residual_only / tot.fa_total,
                "wet_share_clean_hours": float((d.wet_share_clean * d.clean_hours).sum() / tot.clean_hours),
                "wet_share_false_alarms": float(np.nansum(d.wet_share_fa * d.fa_total) / tot.fa_total)}
        sig4(pd.DataFrame([summ])).to_csv(run.dir / "summary.csv", index=False)
        run.note = "; ".join(f"{k} {v:.3f}" for k, v in summ.items())
        print(pd.Series(summ).round(4).to_string())
        print(st_tab.round(4).to_string())


if __name__ == "__main__":
    main()
