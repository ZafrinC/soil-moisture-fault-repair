"""B13 1.1: evaluation of the frozen revision-4 alarm-conditional (Mondrian) repair-interval arm on the held-out
(20, hybrid-v2) and fresh (33, hybrid-v3; hybrid-v2 also reported) cohorts. Same cases, windows and test seeds as
B11 (reads the b11_hourly caches: frozen pipeline outputs per hour). Evaluation of r4 Mondrian arm; not used to
change any earlier result. Nothing is fitted, tuned or selected here.

Usage: python -m experiments.b13_mondrian_score

Interval per hour:
  frozen ACI   yhat +- halfw (cache; unchanged)
  Mondrian     non-alarmed hours: frozen ACI (unchanged); alarmed hours: yhat +- q_g1(age) * s(gap, wet), with
               q_g1 from config/frozen.yaml intervals.mondrian_alarm (age <= 6 h / > 6 h) and the frozen residual
               scale s (rebuilt from development data exactly as in the pipeline).
Outputs (results/b13_mondrian_score/<ts>/):
  interval_subsets.csv   coverage / mean width on all, uncorrupted, true fault, detected, repaired, abstained,
                         false-alarm hours (layout of b11_analyze a1_interval_subsets.csv) for both arms
  repaired_by_station.csv, repaired_station_summary.csv (median, worst, stations < 0.85, Wilcoxon Mondrian vs ACI)
  gate_sensitivity.csv   SENSITIVITY ONLY (frozen gate unchanged): gate with the Mondrian width at the same tau_w
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.b11_analyze import SUBSETS, TAU_D, TAU_W, gate_eval, last_trusted_seg, load
from experiments.common import Run, require_frozen
from experiments.e_recon_dev import sig4
from experiments.heldout import dev_stations, load_station
from experiments.pipeline import Context
from intervals.scale import scale_at, wet_mask
from policy.gate import ABSTAIN, REPAIR

SETUPS = {"heldout": [("hybrid-v2", "", "gated_lgbm_aci")],
          "fresh": [("hybrid-v3", "_v3", "gated_v3"), ("hybrid-v2", "", "gated_lgbm_aci")]}


def mondrian_hw(M, scale, g, wet):
    q = np.where(g <= M["age_split_h"], M["q_age_le"], M["q_age_gt"]) if M["split_by_anchor_age"] else M["q_all"]
    return q * scale_at(scale, g, wet)


def main() -> None:
    F = require_frozen()
    if int(F.get("revision", 0)) < 4 or "mondrian_alarm" not in F["intervals"]:
        raise SystemExit("frozen revision 4 with intervals.mondrian_alarm is required")
    M = F["intervals"]["mondrian_alarm"]
    with Run("b13_mondrian_score", "python -m experiments.b13_mondrian_score") as run:
        ctx = Context(F, dev_stations(), with_cqr=False)
        scale = ctx.scale
        acc, st_rows, gate_in = {}, [], {}
        for set_, setups in SETUPS.items():
            for wban, P in load(set_):
                H = P["hourly"]
                st = load_station(wban)
                wet_all = wet_mask(st.F)
                lo_of = {(r["window"], r["seed"]): int(r["lo"]) for r in P["recs"]}
                lo = np.array([lo_of[(w, s)] for w, s in zip(H.window.astype(int), H.seed.astype(int))])
                wet = wet_all[lo + H.i.to_numpy(int)]
                ok = H.scored.to_numpy() & np.isfinite(H.truth.to_numpy(float))
                lab = H.label.to_numpy() > 0
                truth = H.truth.to_numpy(float)
                for tag, sfx, gcol in setups:
                    al = H[f"alarm{sfx}"].to_numpy()
                    yh, hw = H[f"yhat{sfx}"].to_numpy(float), H[f"halfw{sfx}"].to_numpy(float)
                    g = H[f"gap{sfx}"].to_numpy(int)
                    stt = H[f"st_{gcol}"].to_numpy()
                    hw_m = np.where(al, mondrian_hw(M, scale, g, wet), hw)
                    sub = {"all": ok, "uncorrupted": ok & ~lab, "true_fault": ok & lab, "detected_fault": ok & lab & al,
                           "repaired_fault": ok & lab & (stt == REPAIR), "abstained_fault": ok & lab & (stt == ABSTAIN),
                           "false_alarm": ok & ~lab & al}
                    for arm, h in (("frozen ACI", hw), ("Mondrian (r4)", hw_m)):
                        fin = np.isfinite(yh) & np.isfinite(h)
                        ins = np.abs(truth - yh) <= h
                        for k, m in sub.items():
                            a = acc.setdefault((set_, tag, arm, k), [0, 0, 0, 0.0])
                            a[0] += int(m.sum()); a[1] += int((m & fin).sum()); a[2] += int((m & fin & ins).sum())
                            a[3] += float(np.nansum(2 * h[m & fin]))
                        m = sub["repaired_fault"] & fin
                        st_rows.append({"set": set_, "detector": tag, "arm": arm, "wban": wban, "hours": int(m.sum()),
                                        "coverage": float(ins[m].mean()) if m.any() else np.nan,
                                        "mean_width": float(np.mean(2 * h[m])) if m.any() else np.nan})
                    Hs = H[ok]
                    fill = last_trusted_seg(H, f"alarm{sfx}")[ok]
                    base = {"alarm": al[ok], "yhat": yh[ok], "dloc": np.abs(yh[ok] - H[f"locf{sfx}"].to_numpy(float)[ok]),
                            "obs": Hs.obs.to_numpy(float), "truth": truth[ok], "fault": lab[ok], "fill": fill}
                    for arm, h in (("frozen ACI width (= frozen gate)", hw), ("Mondrian width", hw_m)):
                        gate_in.setdefault((set_, tag, arm), []).append({**base, "hw": h[ok]})
                P = H = st = None
                print(f"{set_} {wban} done", flush=True)

        rows = [{"set": s, "detector": d, "arm": a, "subset": k, "hours": v[0], "hours_with_interval": v[1],
                 "coverage": v[2] / v[1] if v[1] else np.nan, "mean_width": v[3] / v[1] if v[1] else np.nan}
                for (s, d, a, k), v in acc.items()]
        T = pd.DataFrame(rows)
        T["subset"] = pd.Categorical(T.subset, SUBSETS)
        T = T.sort_values(["set", "detector", "subset", "arm"])
        sig4(T).to_csv(run.dir / "interval_subsets.csv", index=False)
        S = pd.DataFrame(st_rows)
        sig4(S).to_csv(run.dir / "repaired_by_station.csv", index=False)
        summ = []
        for (s, d), g in S.groupby(["set", "detector"]):
            w = g.pivot(index="wban", columns="arm", values="coverage").dropna()
            row = {"set": s, "detector": d, "n_stations": len(w)}
            for arm in ("frozen ACI", "Mondrian (r4)"):
                row.update({f"{arm}: median": w[arm].median(), f"{arm}: worst": w[arm].min(),
                            f"{arm}: stations_below_0.85": int((w[arm] < 0.85).sum())})
            diff = w["Mondrian (r4)"] - w["frozen ACI"]
            row.update({"median_diff": diff.median(), "mondrian_higher_stations": int((diff > 0).sum()),
                        "p_wilcoxon": float(wilcoxon(diff).pvalue) if (diff != 0).any() else 1.0})
            summ.append(row)
        SM = pd.DataFrame(summ)
        sig4(SM).to_csv(run.dir / "repaired_station_summary.csv", index=False)
        sens = []
        for (s, d, arm), parts in gate_in.items():
            G = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            sens.append({"set": s, "detector": d, "gate_width": arm, **gate_eval(G, TAU_W, TAU_D)})
        GS = pd.DataFrame(sens)
        GS["note"] = "sensitivity only; frozen gate unchanged"
        sig4(GS).to_csv(run.dir / "gate_sensitivity.csv", index=False)
        print(T[T.subset.isin(["uncorrupted", "repaired_fault", "abstained_fault", "false_alarm"])].round(4).to_string())
        print(SM.round(4).to_string())
        print(GS.round(4).to_string())
        r = T[(T.set == "heldout") & (T.subset == "repaired_fault") & (T.arm == "Mondrian (r4)")].iloc[0]
        f = T[(T.set == "fresh") & (T.detector == "hybrid-v3") & (T.subset == "repaired_fault") & (T.arm == "Mondrian (r4)")].iloc[0]
        run.note = (f"repaired-fault coverage Mondrian: held-out {r.coverage:.4f} (width {r.mean_width:.4f}), "
                    f"fresh v3 {f.coverage:.4f} (width {f.mean_width:.4f})")


if __name__ == "__main__":
    main()
