"""E9b: where irrigation decision errors come from (DIAGNOSIS ONLY; no setting changed).

Usage: python -m experiments.e9b_irrigation_diag

For every held-out case in E4's series (same threshold trigger, same +-6 h matching, same
unresolved-hour fallback as E9), each false or missed event is located:
  near_fault   within 24 h after the start of, or inside, an injected SM5 fault window
  near_alarm   otherwise, within 24 h of an hour the policy changed (repair or abstain)
  elsewhere    neither: timing drift carried by the 24 h refractory chain
Outputs: error_location.csv (pooled by role x policy x location).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import ROOT
from experiments.e_recon_dev import sig4
from experiments.heldout import HeldoutRun, load_station, setup
from irrigation import trigger as T
from irrigation.fallback import fill_unresolved
from irrigation.metrics import MATCH_H
from policy.gate import KEEP

POLS = ["none", "always_locf", "always_lgbm", "risk_aware", "gated_lgbm_aci", "oracle_lgbm", "oracle_gated"]


def near(mask, k=24):
    """True at t if mask is true anywhere in [t - k, t]."""
    c = np.r_[0, np.cumsum(mask.astype(int))]
    i = np.arange(len(mask))
    return (c[i + 1] - c[np.clip(i + 1 - (k + 1), 0, None)]) > 0


def main():
    setup()
    with HeldoutRun("e9b_irrigation_diag") as run:
        S = pd.read_parquet(ROOT / "results/e4_faults/latest/series.parquet")
        rows = []
        for wban, Sw in S.groupby("wban"):
            st = load_station(wban)
            thr = T.threshold(st.df["SOIL_MOISTURE_5"].where(st.df.elig_sm5))
            for (win, seed), d in Sw.groupby(["window", "seed"]):
                sc = d.scored.to_numpy()
                truth = d.truth.to_numpy(float)
                fault = near(d.label.to_numpy() > 0)
                et = T.events(np.where(sc, truth, np.nan), thr)
                for p in POLS:
                    y = d[p].to_numpy(float)
                    stt = d[f"st_{p}"].to_numpy()
                    y = fill_unresolved(y, stt, d.obs.to_numpy(float))
                    es = T.events(np.where(sc, y, np.nan), thr)
                    changed = near(stt != KEEP)
                    fe = [e for e in es if not np.any(np.abs(et - e) <= MATCH_H)]
                    me = [e for e in et if not np.any(np.abs(es - e) <= MATCH_H)]
                    for kind, lst in (("false", fe), ("missed", me)):
                        for e in lst:
                            loc = "near_fault" if fault[e] else ("near_alarm" if changed[e] else "elsewhere")
                            rows.append({"role": d.role.iloc[0], "policy": p, "kind": kind, "location": loc})
            print(wban, "done", flush=True)
        R = pd.DataFrame(rows)
        out = R.groupby(["role", "policy", "kind", "location"]).size().rename("events").reset_index()
        sig4(out).to_csv(run.dir / "error_location.csv", index=False)
        piv = out[out.role == "heldout"].pivot_table(index="policy", columns=["kind", "location"], values="events",
                                                      fill_value=0)
        print(piv.to_string())
        run.note = "irrigation error locations (diagnosis only)"


if __name__ == "__main__":
    main()
