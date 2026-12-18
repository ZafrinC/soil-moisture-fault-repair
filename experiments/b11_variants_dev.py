"""B11 part B1/B2: select the new reconstructor variants on DEVELOPMENT data only.

# ROLE: tuning

Usage: python -m experiments.b11_variants_dev

Protocol identical to experiments/e_recon_dev.py: the 5 development stations, tune year 2022, tuning masks
(gap blocks of 3-48 h, ~10% of hours, faults/placement.py), select on seeds 11 and 23 by RMSE, report on 37, 41, 53.
Nothing here reads held-out or fresh stations or the test fault family.
Grids (12 settings for each member of the 2x2, matching the lgbm_delta grid size):
  lgbm_abs   num_leaves {15, 31, 63} x learning_rate {0.03, 0.1} x n_estimators {300, 1000}  (= lgbm_delta grid)
  rf_abs     n_estimators {50, 100} x min_samples_leaf {5, 20} x max_features {0.33, 0.66, 1.0};
  rf_delta   same grid; max_samples = 0.5 for every RF setting (fixed, not tuned; bounds memory: ~3.3 MB per
             tree at min_samples_leaf 5, so 300-tree forests would not fit the 16 GB laptop alongside the pipeline)
  lgbm_delta not re-tuned: frozen r1 hyperparameters (its own 12-setting grid was selected in B2)
  arx        p in {1, 2, 3, 6, 12, 24}
  kalman     q in {1e-8, 1e-7, 1e-6, 1e-5, 1e-4} x r in {1e-7, 1e-6, 1e-5, 1e-4}  (20)
Outputs: results/b11_variants_dev/<ts>/{grid.csv, selected.json, report_overall.csv, report_by_gap.csv}.
"""
from __future__ import annotations

import json
import time
from itertools import product

import numpy as np
import pandas as pd

from experiments.common import Run
from experiments.e_recon_dev import CFG, SELECT_SEEDS, evaluate, load_dev, make_masks, sig4, summarize
from models import reconstructors as R
from models.variants import ARX, KalmanFilter, TreeModel

REPORT_SEEDS = [37, 41, 53]
LGBM_GRID = {"num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.1], "n_estimators": [300, 1000]}
RF_GRID = {"n_estimators": [50, 100], "min_samples_leaf": [5, 20], "max_features": [0.33, 0.66, 1.0]}
ARX_P = [1, 2, 3, 6, 12, 24]
KF_Q = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4]
KF_R = [1e-7, 1e-6, 1e-5, 1e-4]


def main() -> None:
    import yaml
    from experiments.common import ROOT
    F = yaml.safe_load((ROOT / "config/frozen.yaml").read_text())      # only to reuse the frozen lgbm_delta params
    with Run("b11_variants_dev", "python -m experiments.b11_variants_dev") as run:
        t0 = time.time()
        dev = load_dev()
        masks = make_masks(dev)
        data = R.training_rows(dev, "train", np.random.default_rng(42))
        rows, best = [], {}

        def score(name, model, params):
            ts = time.time()
            if isinstance(model, TreeModel):
                model.fit(dev, data=data)
            else:
                model.fit(dev)
            fit_s = time.time() - ts
            s = summarize(evaluate(model, dev, masks, SELECT_SEEDS).assign(k=0), ["k"]).iloc[0]
            rows.append({"model": name, **{k: str(v) for k, v in params.items()}, "params": json.dumps(params),
                         "select_rmse": s.rmse, "select_mae": s.mae, "fit_s": fit_s})
            print(f"{name} {params} rmse {s.rmse:.5f} ({fit_s:.0f}s fit, total {time.time()-t0:.0f}s)", flush=True)
            return s.rmse

        for nl, lr, ne in product(*LGBM_GRID.values()):
            p = {"num_leaves": nl, "learning_rate": lr, "n_estimators": ne}
            score("lgbm_abs", TreeModel("lgbm", "abs", **p), p)
        for tgt in ("abs", "delta"):
            for ne, msl, mf in product(*RF_GRID.values()):
                p = {"n_estimators": ne, "min_samples_leaf": msl, "max_features": mf, "max_samples": 0.5}
                score(f"rf_{tgt}", TreeModel("rf", tgt, **p), p)
        for p_ in ARX_P:
            score("arx", ARX(p_), {"p": p_})
        for q, r in product(KF_Q, KF_R):
            score("kalman_filter", KalmanFilter(q, r), {"q": q, "r": r})
        G = pd.DataFrame(rows)
        sig4(G.copy()).to_csv(run.dir / "grid.csv", index=False)
        for m, g in G.groupby("model"):
            best[m] = json.loads(g.loc[g.select_rmse.idxmin(), "params"])
        best["lgbm_delta"] = dict(F["reconstructors"]["lgbm_delta"])
        sel = {"note": "B11: selected on development tune seeds 11, 23 (min RMSE on hidden gap blocks); "
                       "lgbm_delta = frozen r1 hyperparameters (not re-tuned). Not frozen by this script.",
               "selected": best}
        (run.dir / "selected.json").write_text(json.dumps(sel, indent=2))
        # report seeds
        rep, gap = [], []
        builders = {"lgbm_abs": lambda p: TreeModel("lgbm", "abs", **p), "lgbm_delta": lambda p: TreeModel("lgbm", "delta", **p),
                    "rf_abs": lambda p: TreeModel("rf", "abs", **p), "rf_delta": lambda p: TreeModel("rf", "delta", **p),
                    "arx": lambda p: ARX(p["p"]), "kalman_filter": lambda p: KalmanFilter(p["q"], p["r"])}
        for m, p in best.items():
            mdl = builders[m](p)
            mdl.fit(dev, data=data) if isinstance(mdl, TreeModel) else mdl.fit(dev)
            e = evaluate(mdl, dev, masks, REPORT_SEEDS).assign(method=m)
            rep.append(summarize(e, ["method"]))
            gap.append(summarize(e, ["method", "gap"]))
        sig4(pd.concat(rep)).to_csv(run.dir / "report_overall.csv", index=False)
        sig4(pd.concat(gap)).to_csv(run.dir / "report_by_gap.csv", index=False)
        print(pd.concat(rep).round(5).to_string())
        run.note = "; ".join(f"{m}: {json.dumps(p)}" for m, p in best.items())


if __name__ == "__main__":
    main()
