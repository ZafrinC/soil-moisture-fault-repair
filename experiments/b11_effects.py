"""B11 A6: effect sizes with 95% bootstrap CIs for every paired Wilcoxon test (evaluation only).

Usage: python -m experiments.b11_effects

Effect size = median over stations of the paired difference (first - second), as reported with each test.
95% CI = percentile bootstrap over stations (stations resampled with replacement, 10,000 replicates, seed 42).
Also reports the Hodges-Lehmann estimate (median of Walsh averages), which is the estimator matched to the
Wilcoxon signed-rank test, and the Wilcoxon p (two-sided, recomputed; equals the published p).
Tests covered:
  held-out (E10, 20 stations): detection macro-F1 hybrid-v2 vs every detector; fault-hour RMSE gated vs every
      policy; trigger decision accuracy gated vs every policy (+ Holm p copied from E10);
  held-out irrigation: trigger false events gated vs no repair (E9);
  fresh (B10, 33 stations) and post hoc held-out (B10): every row of paired_tests.csv, recomputed from the
      unrounded per-station cache (reproduces the published B10 p-values).
Output: results/b11_effects/<ts>/effect_sizes.csv; in_paper = the test is quoted in paper/sections/results.tex.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.common import ROOT, Run
from experiments.e_recon_dev import sig4

B, SEED = 10000, 42


def hl(d):
    w = (d[:, None] + d[None, :]) / 2
    return float(np.median(w[np.triu_indices(len(d))]))


def effect(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    d = x[ok] - y[ok]
    rng = np.random.default_rng(SEED)
    bs = np.median(d[rng.integers(0, len(d), (B, len(d)))], axis=1)
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return {"n_stations": int(ok.sum()), "median_diff": float(np.median(d)), "ci_low": float(np.quantile(bs, 0.025)),
            "ci_high": float(np.quantile(bs, 0.975)), "hodges_lehmann": hl(d), "p_wilcoxon": float(p)}


def unrounded(exp_dir):
    """B10 per-station tables recomputed from the per-station cache (no 4-significant-figure rounding, which
    creates ties and switches scipy's Wilcoxon from the exact to the normal approximation)."""
    import pickle
    from experiments.pipeline import finalize
    from policy.gate import repair_metrics
    parts = sorted((exp_dir).glob("_parts_*"))[-1]
    ds, rs, ts = [], [], []
    for f in sorted(parts.glob("*.pkl")):
        with open(f, "rb") as fh:
            P = pickle.load(fh)
        w = f.stem
        D = pd.DataFrame(P["det"])
        for d, g in D.groupby("detector"):
            ds.append({"wban": w, "detector": d, **finalize(list(g.counts), P["types"])})
        for k, v in P["rep"].items():
            rs.append({"wban": w, "policy": k, **repair_metrics(*v)})
        T = pd.DataFrame(P["trig"])
        ts += [{"wban": w, "policy": k, "false_events": float(g.false_events.sum())} for k, g in T.groupby("policy")]
        P = None
    return pd.DataFrame(ds), pd.DataFrame(rs), pd.DataFrame(ts)


def main() -> None:
    with Run("b11_effects", "python -m experiments.b11_effects") as run:
        rows = []
        r = ROOT / "results"
        W = pd.read_csv(r / "e10_stats/latest/wilcoxon.csv")
        det = pd.read_csv(r / "e4_faults/latest/detection_by_station.csv", dtype={"wban": str})
        det = det[det.role == "heldout"].pivot(index="wban", columns="detector", values="macro_f1")
        rep = pd.read_csv(r / "e4_faults/latest/repair_by_station.csv", dtype={"wban": str})
        rep = rep[rep.role == "heldout"].pivot(index="wban", columns="policy", values="rmse_fault")
        trg = pd.read_csv(r / "e9_irrigation/latest/trigger_by_station.csv", dtype={"wban": str})
        trg = trg[trg.role == "heldout"]
        acc = trg.pivot(index="wban", columns="policy", values="decision_accuracy")
        fev = trg.pivot(index="wban", columns="policy", values="false_events")
        paper = {("detection", "rules"), ("detection", "flagit_like"), ("repair", "always_locf"),
                 ("repair", "risk_aware"), ("repair", "always_lgbm"), ("repair", "none"), ("irrigation", "none")}
        src = {"detection": det, "repair": rep, "irrigation": acc}
        for w in W.itertuples():
            T = src[w.family]
            e = effect(T[w.proposed], T[w.baseline])
            rows.append({"set": "heldout (E10)", "test": f"{w.family} {w.metric}: {w.proposed} - {w.baseline}",
                         **e, "p_holm_published": w.p_holm, "in_paper": (w.family, w.baseline) in paper})
        rows.append({"set": "heldout (E9)", "test": "irrigation trigger false_events: gated_lgbm_aci - none",
                     **effect(fev["gated_lgbm_aci"], fev["none"]), "in_paper": False})
        for s, tag in (("b10_fresh", "fresh (B10)"), ("b10_heldout_posthoc", "heldout post hoc (B10)")):
            DS, RS, TS = unrounded(r / s)
            far = DS.pivot(index="wban", columns="detector", values="far")
            mf = DS.pivot(index="wban", columns="detector", values="macro_f1")
            rp = RS.pivot(index="wban", columns="policy", values="rmse_fault")
            fe = TS.pivot(index="wban", columns="policy", values="false_events")
            tests = [("detection far: hybrid_v3 - hybrid_v2", far.hybrid_v3, far.hybrid_v2, True),
                     ("detection macro_f1: hybrid_v3 - hybrid_v2", mf.hybrid_v3, mf.hybrid_v2, False),
                     ("detection macro_f1: hybrid_v3 - flagit_like", mf.hybrid_v3, mf.flagit_like, False),
                     ("detection macro_f1: hybrid_v3 - rules", mf.hybrid_v3, mf.rules, False)]
            for b in ("gated_v2", "always_locf", "risk_aware", "none"):
                tests.append((f"repair rmse_fault: gated_v3 - {b}", rp.gated_v3, rp[b], b != "gated_v2"))
            tests.append(("repair rmse_fault: gated_v2 - always_locf", rp.gated_v2, rp.always_locf, False))
            tests.append(("irrigation trigger false_events: gated_v3 - none", fe.gated_v3, fe.none, True))
            tests.append(("irrigation trigger false_events: gated_v3 - gated_v2", fe.gated_v3, fe.gated_v2, False))
            for name, x, y, ip in tests:
                rows.append({"set": tag, "test": name, **effect(x, y), "in_paper": ip and s == "b10_fresh"})
        O = pd.DataFrame(rows)
        sig4(O).to_csv(run.dir / "effect_sizes.csv", index=False)
        print(O[["set", "test", "n_stations", "median_diff", "ci_low", "ci_high", "p_wilcoxon", "in_paper"]].to_string())
        run.note = f"{len(O)} tests, {int(O.in_paper.sum())} quoted in the paper"


if __name__ == "__main__":
    main()
