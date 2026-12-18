"""B11 A2 addendum: per-station paired tests of fault-hour RMSE under the two identical-hour-set conventions.

Usage: python -m experiments.b11_a2_stations

For each station: fault-hour RMSE of every policy under (a) policy_specific (paper convention), (b) excluded
(fault hours where every realistic policy has a value), (c) locf_filled (unresolved hours filled with the
policy's last trusted value; hours without trusted history dropped for all). Wilcoxon signed-rank over stations,
gated - baseline, two-sided; effect = median paired difference with a 10,000-replicate station bootstrap 95% CI.
Outputs: results/b11_a2_stations/<ts>/{rmse_by_station.csv, paired.csv}.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.b11_analyze import ORACLE_FR, ORACLE_HO, REALISTIC_FR, REALISTIC_HO, conv_block, load, rmse
from experiments.common import Run
from experiments.e_recon_dev import sig4


def main() -> None:
    with Run("b11_a2_stations", "python -m experiments.b11_a2_stations") as run:
        rows = []
        for s in ("heldout", "fresh"):
            real = REALISTIC_HO if s == "heldout" else REALISTIC_FR
            for wban, P in load(s):
                H = P["hourly"]
                ok = H.scored.to_numpy() & np.isfinite(H.truth.to_numpy(float))
                d = conv_block(H, ok, real, wban, set_=s)
                f = d.fault.to_numpy()
                excl = f & np.all([np.isfinite(d[f"o_{p}"]) for p in real], axis=0)
                fill = f & np.all([np.isfinite(d[f"f_{p}"]) for p in real], axis=0)
                for p in real:
                    e = d[f"o_{p}"].to_numpy() - d.truth.to_numpy()
                    ef = d[f"f_{p}"].to_numpy() - d.truth.to_numpy()
                    rows.append({"set": s, "wban": wban, "policy": p, "policy_specific": rmse(e[f]),
                                 "excluded": rmse(e[excl]), "locf_filled": rmse(ef[fill])})
                P = H = d = None
        R = pd.DataFrame(rows)
        sig4(R.copy()).to_csv(run.dir / "rmse_by_station.csv", index=False)
        out = []
        rng = np.random.default_rng(42)
        for s, g in R.groupby("set"):
            gated = "gated_lgbm_aci" if s == "heldout" else "gated_v3"
            for conv in ("policy_specific", "excluded", "locf_filled"):
                pv = g.pivot(index="wban", columns="policy", values=conv)
                for b in pv.columns:
                    if b in (gated, "gated_lgbm_aci", "gated_v3"):
                        continue
                    x = (pv[gated] - pv[b]).dropna().to_numpy()
                    bs = np.median(x[rng.integers(0, len(x), (10000, len(x)))], axis=1)
                    out.append({"set": s, "convention": conv, "comparison": f"{gated} - {b}", "n_stations": len(x),
                                "median_diff": float(np.median(x)), "ci_low": float(np.quantile(bs, 0.025)),
                                "ci_high": float(np.quantile(bs, 0.975)), "gated_better_stations": int((x < 0).sum()),
                                "p_wilcoxon": float(wilcoxon(x).pvalue) if (x != 0).any() else 1.0})
        O = pd.DataFrame(out)
        sig4(O).to_csv(run.dir / "paired.csv", index=False)
        print(O.round(5).to_string())


if __name__ == "__main__":
    main()
