"""B13 1.2 + 1.3 (evaluation only; frozen pipeline unchanged; nothing fitted, tuned or selected).

Usage: python -m experiments.b13_eval

1.2  Table II (ACI repair-interval coverage by hour type, held-out cohort, hybrid-v2) recomputed EXCLUDING
     Kingston, RI (54797), from the B11 hourly caches (same function as b11_analyze A1).
     -> table2_excl_kingston.csv (with the all-station values alongside for reference)
1.3  Station-level significance of the identical-hour-set margin, gated vs LOCF (and vs risk-aware, no repair),
     from results/b11_a2_stations/latest/paired.csv: conventions (i) excluded = fault hours where every realistic
     policy produced a value, (ii) locf_filled = unresolved hours filled with the last trusted value. Holm
     correction within each (set, convention) over the three comparisons {LOCF, risk-aware, no repair}.
     -> margin_station_tests.csv
"""
from __future__ import annotations

import pandas as pd

from experiments.b11_analyze import SUBSETS, a1_rows, load
from experiments.common import ROOT, Run, require_frozen
from experiments.e_recon_dev import sig4

KINGSTON = "54797"


def holm(p):
    p = pd.Series(p).reset_index(drop=True)
    order = p.sort_values().index
    m, out, run = len(p), pd.Series(index=p.index, dtype=float), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        out[i] = run
    return out.to_numpy()


def main() -> None:
    require_frozen()
    with Run("b13_eval", "python -m experiments.b13_eval") as run:
        acc = {"all_stations": {}, "excl_kingston": {}}
        for wban, P in load("heldout"):
            r = a1_rows(P["hourly"], "heldout", "hybrid-v2", "", "gated_lgbm_aci")
            for key in (["all_stations"] + ([] if wban == KINGSTON else ["excl_kingston"])):
                for k, v in r.items():
                    a = acc[key].setdefault(k, [0, 0, 0, 0.0])
                    for j in range(4):
                        a[j] += v[j]
        rows = []
        for key, d in acc.items():
            for k in SUBSETS:
                n, nf, nin, w = d[k]
                rows.append({"stations": key, "subset": k, "hours": n, "hours_with_interval": nf,
                             "coverage": nin / nf, "mean_width": w / nf})
        T = pd.DataFrame(rows)
        sig4(T).to_csv(run.dir / "table2_excl_kingston.csv", index=False)
        print(T.round(4).to_string())

        Pd = pd.read_csv(ROOT / "results/b11_a2_stations/latest/paired.csv")
        Pd = Pd[Pd.convention.isin(["excluded", "locf_filled"])].copy()
        Pd["baseline"] = Pd.comparison.str.split(" - ").str[1]
        Pd = Pd[Pd.baseline.isin(["always_locf", "risk_aware", "none"])].copy()
        Pd["p_holm"] = 0.0
        for _, g in Pd.groupby(["set", "convention"]):
            Pd.loc[g.index, "p_holm"] = holm(g.p_wilcoxon)
        Pd["convention_label"] = Pd.convention.map({"excluded": "(i) identical hours, unresolved excluded",
                                                    "locf_filled": "(ii) identical hours, unresolved LOCF-filled"})
        cols = ["set", "convention", "convention_label", "comparison", "n_stations", "gated_better_stations",
                "median_diff", "ci_low", "ci_high", "p_wilcoxon", "p_holm"]
        sig4(Pd[cols].copy()).to_csv(run.dir / "margin_station_tests.csv", index=False)
        print(Pd[cols].to_string())
        k = T[(T.stations == "excl_kingston") & (T.subset == "repaired_fault")].iloc[0]
        run.note = f"excl Kingston repaired-fault coverage {k.coverage:.4f} width {k.mean_width:.4f}"


if __name__ == "__main__":
    main()
