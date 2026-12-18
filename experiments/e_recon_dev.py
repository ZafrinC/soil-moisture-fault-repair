"""B2: reconstructors on the development stations (tune year 2022).

Usage: python -m experiments.e_recon_dev

Protocol
  * Fit every method on the train split (2019-2021) of the 5 development stations.
  * In the tune split (2022) of each development station, hide SM5 in non-overlapping gap
    blocks of length {3, 6, 12, 24, 48} h covering ~10% of eligible hours, each after
    >= 24 h of eligible history (faults/placement.py). Placement seeds = tuning seeds.
  * Each method reconstructs the hidden hours from the trusted history (SM5 outside blocks).
    Scored hours = hidden hours whose truth is eligible.
  * LightGBM hyperparameters (lgbm_delta grid; lgbm_edge grid with <= 100 trees and
    <= 15 leaves) are SELECTED on seeds {11, 23} and REPORTED on seeds {37, 41, 53}.
  * Also reported: one-step nowcast (anchor = t-1) on all eligible tune hours.
Outputs (results/e_recon_dev/<ts>/): masks.parquet, grid_lgbm.csv, selected.json,
  metrics_by_gap.csv, metrics_overall.csv, metrics_by_station.csv, nowcast.csv,
  runtime.csv; figs/e_recon_dev_rmse_by_gap.{pdf,png}
"""
from __future__ import annotations

import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments.common import ROOT, Run
from faults.placement import mask_from_windows, place_windows
from features.build import last_trusted_before
from models import reconstructors as R

CFG = yaml.safe_load((ROOT / "config/base.yaml").read_text())
LENGTHS = [3, 6, 12, 24, 48]
SELECT_SEEDS = [11, 23]
REPORT_SEEDS = [37, 41, 53]
GRID = {"num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.1], "n_estimators": [300, 1000]}
EDGE_GRID = {"num_leaves": [7, 15], "learning_rate": [0.05, 0.1, 0.2], "n_estimators": [100]}
ART = ROOT / "models/artifacts"


def load_dev() -> list[R.Station]:
    st = pd.read_csv(ROOT / "results/e1/latest/stations.csv", dtype={"wban": str})
    dev = st.loc[st["role"] == "dev", "wban"].tolist()
    assert len(dev) == 5
    return [R.Station(w, pd.read_parquet(ROOT / CFG["data"]["processed_dir"] / f"{w}.parquet")) for w in dev]


def make_masks(stations) -> dict:
    out = {}
    for seed in CFG["seeds"]["fault_tune"]:
        for k, st in enumerate(stations):
            rng = np.random.default_rng([seed, k])
            win = place_windows(st.eligible, st.split == "tune", LENGTHS, rng)
            out[(seed, st.wban)] = win
    return out


def evaluate(model, stations, masks, seeds) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        for st in stations:
            win = masks[(seed, st.wban)]
            m = mask_from_windows(len(st.y), win)
            trusted = st.trusted0 & ~m
            pos = np.flatnonzero(m)
            pred = model.reconstruct(st, trusted, pos)
            L = np.zeros(len(st.y), dtype=int)
            for s, l in win:
                L[s:s + l] = l
            ok = st.eligible[pos]
            rows.append(pd.DataFrame({"seed": seed, "wban": st.wban, "gap": L[pos][ok],
                                      "y": st.y[pos][ok], "yhat": pred[ok]}))
    return pd.concat(rows, ignore_index=True)


def summarize(err: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    e = err.assign(se=(err.yhat - err.y) ** 2, ae=(err.yhat - err.y).abs(), miss=err.yhat.isna())
    g = e.groupby(keys)
    out = pd.DataFrame({"n": g.size(), "rmse": np.sqrt(g.se.mean()), "mae": g.ae.mean(),
                        "undefined_frac": g.miss.mean()}).reset_index()
    return out


def sig4(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.select_dtypes("float").columns:
        df[c] = df[c].map(lambda v: float(f"{v:.4g}") if pd.notna(v) else v)
    return df


def nowcast(models, stations) -> pd.DataFrame:
    rows = []
    for st in stations:
        pos = np.flatnonzero((st.split == "tune") & st.eligible)
        a = pos - 1
        ok = st.trusted0[a]
        pos, a = pos[ok], a[ok]
        for mdl in models:
            if mdl.name.startswith("lgbm"):
                yhat = mdl.predict_rows(st, st.trusted0, pos, a)
            elif mdl.name == "locf":
                yhat = st.y[a]
            else:
                yhat = mdl.reconstruct(st, st.trusted0, pos)
            rows.append(pd.DataFrame({"method": mdl.name, "wban": st.wban, "y": st.y[pos], "yhat": yhat}))
    return pd.concat(rows, ignore_index=True)


def fig(by_gap: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from figs.style import COLORS, FULL, LABELS, apply, savefig
    apply()
    fig, ax = plt.subplots(figsize=(FULL, 2.6))
    order = by_gap.groupby("method")["rmse"].mean().sort_values().index
    for mth in order:
        d = by_gap[by_gap.method == mth].sort_values("gap")
        causal = mth not in ("linear_interp", "kalman", "saits", "brits")
        ax.plot(d.gap, d.rmse, marker="o", ms=3, color=COLORS.get(mth, "k"),
                ls="-" if causal else "--", lw=1.6 if mth == "lgbm_delta" else 1.0,
                label=LABELS.get(mth, mth) + ("" if causal else " (offline)"))
    ax.set_xscale("log")
    ax.set_xticks(LENGTHS, [str(x) for x in LENGTHS])
    ax.set_xlabel("Gap length (h)")
    ax.set_ylabel("RMSE (m$^3$ m$^{-3}$)")
    ax.set_yscale("log")
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    savefig(fig, "e_recon_dev_rmse_by_gap")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-deep", action="store_true", help="interim run without SAITS/BRITS")
    ap.add_argument("--low-priority", action="store_true")
    a = ap.parse_args()
    if a.low_priority:
        from experiments.common import low_priority
        low_priority(2)
    exp = "e_recon_dev_interim" if a.skip_deep else "e_recon_dev"
    cmd = "python -m experiments.e_recon_dev" + (" --skip-deep" if a.skip_deep else "") + \
          (" --low-priority" if a.low_priority else "")
    with Run(exp, cmd) as run:
        import torch
        from pypots.utils.random import set_random_seed
        torch.manual_seed(R.SEED)
        set_random_seed(R.SEED)
        ART.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        stations = load_dev()
        masks = make_masks(stations)
        mrows = [{"seed": s, "wban": w, "start": stations[[x.wban for x in stations].index(w)].df.index[a],
                  "length_h": L} for (s, w), win in masks.items() for a, L in win]
        pd.DataFrame(mrows).to_parquet(run.dir / "masks.parquet")
        print(f"masks: {len(mrows)} gap blocks, {time.time()-t0:.0f}s", flush=True)

        # ---- LightGBM grids (select on SELECT_SEEDS)
        data = R.training_rows(stations, "train", np.random.default_rng(R.SEED))
        print(f"training rows: {len(data[1])}", flush=True)
        grid_rows, best = [], {}
        for tag, grid in (("lgbm_delta", GRID), ("lgbm_edge", EDGE_GRID)):
            for nl, lr, ne in product(grid["num_leaves"], grid["learning_rate"], grid["n_estimators"]):
                t1 = time.time()
                m = R.LGBMDelta(nl, lr, ne, name=tag, )
                if a.low_priority:
                    m.params["n_jobs"] = 2
                m.fit(stations, data)
                s = summarize(evaluate(m, stations, masks, SELECT_SEEDS).assign(k=0), ["k"]).iloc[0]
                grid_rows.append({"model": tag, "num_leaves": nl, "learning_rate": lr, "n_estimators": ne,
                                  "select_rmse": s.rmse, "select_mae": s.mae, "fit_s": round(time.time() - t1, 1)})
                print(grid_rows[-1], flush=True)
            g = pd.DataFrame([r for r in grid_rows if r["model"] == tag])
            b = g.loc[g.select_rmse.idxmin()]
            best[tag] = {k: (int(b[k]) if k != "learning_rate" else float(b[k]))
                         for k in ("num_leaves", "learning_rate", "n_estimators")}
        sig4(pd.DataFrame(grid_rows)).to_csv(run.dir / "grid_lgbm.csv", index=False)
        (run.dir / "selected.json").write_text(json.dumps(best, indent=1))

        # ---- all methods
        models = [R.LOCF(), R.TrainMean(), R.LinearInterp(), R.Kalman(), R.KNN(), R.RFNoLag(),
                  R.LGBMDelta(**best["lgbm_delta"], name="lgbm_delta"),
                  R.LGBMDelta(**best["lgbm_edge"], name="lgbm_edge"),
                  R.SAITSModel(), R.BRITSModel()]
        if a.skip_deep:
            models = models[:-2]
        if a.low_priority:
            for m in models:
                if isinstance(m, R.LGBMDelta):
                    m.params["n_jobs"] = 2
        errs, rt = [], []
        for mdl in models:
            t1 = time.time()
            mdl.fit(stations, data) if isinstance(mdl, R.LGBMDelta) else mdl.fit(stations)
            fit_s = time.time() - t1
            t1 = time.time()
            e = evaluate(mdl, stations, masks, CFG["seeds"]["fault_tune"]).assign(method=mdl.name,
                                                                                 causal=mdl.causal)
            rt.append({"method": mdl.name, "causal": mdl.causal, "fit_s": round(fit_s, 1),
                       "reconstruct_s": round(time.time() - t1, 1)})
            errs.append(e)
            print(rt[-1], flush=True)
            if isinstance(mdl, R.LGBMDelta) and not a.skip_deep:
                mdl.m.booster_.save_model(str(ART / f"{mdl.name}.txt"))
        err = pd.concat(errs, ignore_index=True)
        rep = err[err.seed.isin(REPORT_SEEDS)]
        by_gap = summarize(rep, ["method", "causal", "gap"])
        overall = summarize(rep, ["method", "causal"]).sort_values("rmse")
        by_st = summarize(rep, ["method", "wban"])
        by_seed = summarize(err, ["method", "seed"])
        for name, d in (("metrics_by_gap", by_gap), ("metrics_overall", overall),
                        ("metrics_by_station", by_st), ("metrics_by_seed_all", by_seed)):
            sig4(d).to_csv(run.dir / f"{name}.csv", index=False)
        nc = nowcast([m for m in models if m.name in ("locf", "lgbm_delta", "lgbm_edge", "rf_nolag")], stations)
        sig4(summarize(nc, ["method"]).sort_values("rmse")).to_csv(run.dir / "nowcast.csv", index=False)
        pd.DataFrame(rt).to_csv(run.dir / "runtime.csv", index=False)
        if not a.skip_deep:
            fig(by_gap)
        run.note = f"selected {best}; " + "; ".join(f"{r.method} {r.rmse:.4f}" for r in overall.itertuples())
        print(overall.to_string())
        print(by_gap.pivot(index="method", columns="gap", values="rmse").round(4).to_string())


if __name__ == "__main__":
    main()
