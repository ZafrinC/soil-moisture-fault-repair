"""E3c: Kingston RI (54797) diagnosis. Read-only: uses E3b hidden-hour rows and the processed
data; no setting is changed and nothing is re-fitted.

Usage: python -m experiments.e3c_kingston

1. Weekly coverage of split CP (step2) and ACI (step3a) at Kingston; the 3 worst weeks
   (>= 24 hidden hours) are plotted: SM5, SM10, hourly rain, and the hidden-hour residuals
   y - yhat with the ACI half-width band -> figs/e3c_kingston.
2. Sensor-artifact screen over the scored test hours of every station (same definitions for
   all, so Kingston can be ranked against the other 24):
     step_rate      share of hours with |dSM5| > 0.02 in 1 h and < 0.2 mm rain in 6 h
     plateau_rate   share of hours inside constant-SM5 runs >= 24 h
     inversion_rate share of hours with SM5 > SM10
     inversion_mean mean (SM5 - SM10) over inverted hours
     resolution     smallest non-zero |dSM5|
     dry_noise      median |dSM5| in hours with no rain in 6 h
     wet_share      share of scored hours with rain > 0.2 mm in 6 h
3. Kingston coverage by wet/dry and by gap length vs the other held-out stations.
Outputs: results/e3c_kingston/<ts>/{weekly_coverage,worst_weeks,artifacts,coverage_by_condition}.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import splits
from detectors.rules import const_run_length
from experiments.common import ROOT
from experiments.e_recon_dev import sig4
from experiments.heldout import HeldoutRun, load_station, setup, short_names, station_table

W = "54797"


def artifacts(wban):
    st = load_station(wban)
    m = splits.scored_mask(st.df.index).to_numpy() & st.eligible
    y = st.y
    y10 = st.df["SOIL_MOISTURE_10"].where(st.df.elig_sm10).to_numpy(float)
    d = np.r_[np.nan, np.diff(y)]
    rain6 = st.F["rain_6h"].to_numpy()
    dry = np.nan_to_num(rain6) < 0.2
    nz = np.abs(d[m & (np.abs(np.nan_to_num(d)) > 0)])
    inv = m & (y > y10)
    return {"wban": wban, "hours": int(m.sum()),
            "step_rate": float(((np.abs(np.nan_to_num(d)) > 0.02) & dry)[m].mean()),
            "plateau_rate": float((const_run_length(y) >= 24)[m].mean()),
            "inversion_rate": float(inv.sum() / m.sum()),
            "inversion_mean": float(np.nanmean((y - y10)[inv])) if inv.any() else 0.0,
            "resolution": float(nz.min()) if len(nz) else np.nan,
            "dry_noise": float(np.nanmedian(np.abs(d[m & dry]))),
            "wet_share": float((~dry)[m].mean()),
            "sm5_mean": float(np.nanmean(y[m])), "sm10_mean": float(np.nanmean(y10[m]))}


def main():
    setup()
    with HeldoutRun("e3c_kingston") as run:
        H = pd.read_parquet(ROOT / "results/e3b_anatomy/latest/hidden.parquet")
        H["err"] = (H.y - H.yhat_lgbm).abs()
        for k in ("step2", "step3a"):
            H[f"cov_{k}"] = H.err <= H[f"hw_{k}"]
        names = short_names()
        K = H[H.wban == W].copy()
        K["week"] = pd.to_datetime(K.time).dt.to_period("W").dt.start_time
        wk = K.groupby("week").agg(n=("err", "size"), cov_split=("cov_step2", "mean"), cov_aci=("cov_step3a", "mean"),
                                   median_err=("err", "median"), median_hw_aci=("hw_step3a", "median"),
                                   wet_share=("wet", "mean"), median_gap=("gap", "median")).reset_index()
        sig4(wk.copy()).to_csv(run.dir / "weekly_coverage.csv", index=False)
        worst = wk[wk.n >= 24].nsmallest(3, "cov_aci")
        sig4(worst.copy()).to_csv(run.dir / "worst_weeks.csv", index=False)

        A = pd.DataFrame([artifacts(w) for w in station_table().wban])
        A["station"] = A.wban.map(names)
        ho = A[A.wban.isin(station_table().query("role == 'heldout'").wban)]
        for c in ["step_rate", "plateau_rate", "inversion_rate", "dry_noise", "wet_share"]:
            A[f"{c}_rank_desc_of_{len(A)}"] = A[c].rank(ascending=False).astype(int)
        sig4(A.copy()).to_csv(run.dir / "artifacts.csv", index=False)

        rows = []
        for w, d in H[H.role != "dev"].groupby("wban"):
            for cond, dd in [("dry", d[~d.wet]), ("wet", d[d.wet]), ("gap<=6h", d[d.gap <= 6]), ("gap>24h", d[d.gap > 24])]:
                rows.append({"wban": w, "station": names[w], "condition": cond, "n": len(dd),
                             "cov_split": dd.cov_step2.mean(), "cov_aci": dd.cov_step3a.mean(),
                             "median_abs_err": dd.err.median(), "median_hw_aci": dd.hw_step3a.median()})
        Cc = pd.DataFrame(rows)
        sig4(Cc.copy()).to_csv(run.dir / "coverage_by_condition.csv", index=False)
        fig(W, worst, K, names)
        k = A[A.wban == W].iloc[0]
        print(worst.round(3).to_string())
        print(A[["station", "step_rate", "plateau_rate", "inversion_rate", "inversion_mean", "resolution", "dry_noise",
                 "wet_share"]].round(4).to_string())
        print(Cc[Cc.wban == W].round(4).to_string())
        print("held-out medians:", Cc[Cc.wban != W].groupby("condition")[["cov_aci", "median_abs_err"]].median().round(4).to_dict())
        run.note = (f"Kingston worst weeks ACI cov {', '.join(f'{v:.2f}' for v in worst.cov_aci)}; inversion_rate "
                    f"{k.inversion_rate:.3f}; step_rate {k.step_rate:.4f}; plateau_rate {k.plateau_rate:.4f}")


def fig(w, worst, K, names):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from figs.style import FULL, OI, apply, savefig
    apply()
    st = load_station(w)
    n = len(worst)
    fig, axs = plt.subplots(2, n, figsize=(FULL, 3.4), sharex="col", gridspec_kw={"height_ratios": [1.6, 1]})
    axs = np.atleast_2d(axs).reshape(2, n)
    for j, wk in enumerate(sorted(worst.week)):
        a, b = pd.Timestamp(wk), pd.Timestamp(wk) + pd.Timedelta(days=7)
        df = st.df[(st.df.index >= a) & (st.df.index < b)]
        ax = axs[0, j]
        ax.plot(df.index, df.SOIL_MOISTURE_5.where(df.elig_sm5), color=OI["vermillion"], lw=0.9, label="SM5")
        ax.plot(df.index, df.SOIL_MOISTURE_10.where(df.elig_sm10), color=OI["blue"], lw=0.9, label="SM10")
        r = ax.twinx()
        r.bar(df.index, df.P_CALC, width=1 / 24, color=OI["skyblue"], alpha=0.7)
        r.set_ylim(0, max(5, float(df.P_CALC.max() or 0) * 2.5))
        r.tick_params(labelsize=6)
        if j == n - 1:
            r.set_ylabel("Rain (mm h$^{-1}$)", fontsize=7)
        if j == 0:
            ax.set_ylabel("SM (m$^3$ m$^{-3}$)")
            ax.legend(fontsize=6, loc="upper left")
        k = K[(pd.to_datetime(K.time) >= a) & (pd.to_datetime(K.time) < b)].sort_values("time")
        bx = axs[1, j]
        tt = pd.to_datetime(k.time)
        bx.fill_between(tt, -k.hw_step3a, k.hw_step3a, step="mid", color=OI["orange"], alpha=0.3, lw=0,
                        label="ACI half-width")
        bx.plot(tt, k.y - k.yhat_lgbm, ".", ms=2, color="k", label="residual (hidden hours)")
        bx.axhline(0, color="0.5", lw=0.5)
        bx.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        bx.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        bx.tick_params(axis="x", labelsize=6)
        if j == 0:
            bx.set_ylabel("y - $\\hat y$")
            bx.legend(fontsize=6, loc="lower left")
        ax.text(0.5, 1.02, f"week of {a:%d %b %Y}: ACI coverage {worst.set_index('week').loc[wk, 'cov_aci']:.2f}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5)
    fig.tight_layout()
    savefig(fig, "e3c_kingston")


if __name__ == "__main__":
    main()
