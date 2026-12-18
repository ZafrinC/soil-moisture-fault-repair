"""E4b: false-alarm diagnosis for hybrid-v2 on held-out stations. DIAGNOSIS ONLY: no setting is
changed, no detector variant is added or tuned.

Usage: python -m experiments.e4b_far_diag [--smoke]

Re-creates exactly the E4 cases (same stations order, test family, test seeds, placement rng)
for the 20 held-out stations and keeps, for every uncorrupted scored hour (label 0), the
hybrid-v2 alarm and the component(s) that fired:
  flagit_rules (the hybrid's Flagit-like spike/break/plateau rules), cusum, crossdepth,
  aci_exceed (m consecutive interval exceedances), drift (not used in v2, always off)
A sanity check asserts that the false-alarm counts match E4's detection_by_station.csv.
Context per hour (from the clean data; inputs are not corrupted in E4 except SM5/SM10 in the
fault windows, which are not label-0 hours):
  month; soil temperature 5 cm band (<= 2, 2-5, > 5 degC; eligible hours are > 0 degC);
  snowmelt proxy = zero rain in the previous 6 h AND SM5 rising (y_t > y_{t-1}) AND air
  temperature < 0 degC at some hour in the previous 7 days (168 h);
  gap = hours since the detector's anchor (long gaps = alarm carried by a frozen anchor).
Outputs (results/e4b_far_diag/<ts>/): hours_<wban>.parquet for Nunn CO / Baker NV;
  components.csv, by_month.csv, by_soil_temp.csv, by_snowmelt.csv (per station and pooled);
  figs/e4b_far_diag.
"""
from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd

from experiments.e4_faults import gate_params  # noqa: F401  (same module graph as E4)
from experiments.e_recon_dev import sig4
from experiments.heldout import (SMOKE, HeldoutRun, dev_stations, fault_seeds, inject_sm5, load_station, segments,
                                 setup, short_names, stations_to_run)
from experiments.pipeline import Context, Segment

COMP = ["flagit_rules", "cusum", "crossdepth", "aci_exceed", "drift"]
FOCUS = {"94074": "Nunn CO", "53138": "Baker NV"}


def context(st):
    df = st.df
    rain6 = df.P_CALC.rolling(6, min_periods=1).sum().fillna(0).to_numpy()
    y = st.y
    rising = np.r_[False, np.diff(y) > 0]
    tmin7 = df.T_HR_AVG.shift(1).rolling(168, min_periods=1).min().to_numpy()
    st5 = df.SOIL_TEMP_5.to_numpy(float)
    band = np.where(st5 <= 2, "<=2C", np.where(st5 <= 5, "2-5C", ">5C"))
    snow = (rain6 == 0) & rising & (tmin7 < 0)
    return band, snow


def main():
    F = setup()
    with HeldoutRun("e4b_far_diag") as run:
        from experiments.common import ROOT, runlog
        from experiments.memguard import MemoryPause, PeakSampler, free_gb, wait_for_ram
        t0 = time.time()
        ctx = Context(F, dev_stations(), with_cqr=False)
        gint = F["intervals"]["aci_gamma_int"]
        sampler = PeakSampler()
        parts = run.dir / "parts"
        parts.mkdir(exist_ok=True)
        for ks, (wban, role) in enumerate(stations_to_run()):          # same ks as E4
            if role != "heldout" and not SMOKE:
                continue
            try:
                waited = wait_for_ram(2.0, log=lambda m: print(f"{wban}: {m}", flush=True))
            except MemoryPause as e:
                runlog(f"e4b_far_diag station {wban}", 0, "paused-exit", str(e))
                raise SystemExit(f"stopping cleanly before {wban}: {e}")
            sampler.reset()
            ts = time.time()
            st = load_station(wban)
            band, snow = context(st)
            rows = []
            for spec in segments(st, role):
                for seed in fault_seeds(F):
                    df_obs, y5, lab, recs, types = inject_sm5(st, spec, seed, ks)
                    seg = Segment(ctx, wban, df_obs, y5, spec.lo, spec.hi, gamma_int=gint)
                    m = spec.scored & (lab == 0)
                    pos = np.arange(spec.lo, spec.hi)[m]
                    r = pd.DataFrame({"wban": wban, "window": spec.window, "seed": seed, "time": st.df.index[pos],
                                      "alarm": seg.alarm[m], "gap": seg.gap[m].astype("int32"),
                                      "soil_band": band[pos], "snowmelt": snow[pos], "wet": seg.wet[pos]})
                    for j, c in enumerate(COMP):
                        r[c] = seg.o["components"][m, j]
                    rows.append(r)
            R = pd.concat(rows, ignore_index=True)
            R.to_parquet(parts / f"{wban}.parquet")
            R = rows = st = seg = None
            gc.collect()
            pk, fr = sampler.peak_gb(), free_gb()
            if not SMOKE:
                runlog(f"e4b_far_diag station {wban}", time.time() - ts, "station done",
                       f"peak RSS {pk:.2f} GB; free RAM after {fr:.2f} GB; paused {waited:.0f} s before start")
            print(f"{wban} done {time.time()-t0:.0f}s peak {pk:.2f} GB free {fr:.2f} GB", flush=True)
            if SMOKE:
                break

        H = pd.concat([pd.read_parquet(f) for f in sorted(parts.glob("*.parquet"))], ignore_index=True)
        names = short_names()
        H["station"] = H.wban.map(names)
        H["month"] = pd.to_datetime(H.time).dt.month
        if not SMOKE:     # sanity check: identical false-alarm counts to E4
            e4 = pd.read_csv(ROOT / "results/e4_faults/latest/detection_by_station.csv", dtype={"wban": str})
            e4 = e4[(e4.detector == "hybrid_v2") & (e4.role == "heldout")].set_index("wban").far
            mine = H.groupby("wban").alarm.mean()
            assert np.allclose(mine.reindex(e4.index), e4, atol=6e-4), (mine, e4)
            print("FAR matches E4 for all held-out stations", flush=True)
        for w in FOCUS:
            if w in set(H.wban):
                H[H.wban == w].to_parquet(run.dir / f"hours_{w}.parquet")

        groups = [(names.get(w, w), H[H.wban == w]) for w in FOCUS if w in set(H.wban)]
        groups += [("all held-out", H), ("held-out excl. Nunn+Baker", H[~H.wban.isin(list(FOCUS))])]

        # 1. component attribution of false-alarm hours
        crow = []
        for g, d in groups:
            fa = d[d.alarm]
            r = {"group": g, "clean_hours": len(d), "fa_hours": len(fa), "far": d.alarm.mean()}
            for c in COMP[:4]:
                r[f"share_{c}"] = fa[c].mean() if len(fa) else np.nan          # non-exclusive
                r[f"only_{c}"] = (fa[c] & (fa[COMP[:4]].sum(axis=1) == 1)).mean() if len(fa) else np.nan
            r["share_wet"] = fa.wet.mean() if len(fa) else np.nan
            r["share_gap_gt24"] = (fa.gap > 24).mean() if len(fa) else np.nan
            r["median_gap_h"] = fa.gap.median() if len(fa) else np.nan
            crow.append(r)
        sig4(pd.DataFrame(crow)).to_csv(run.dir / "components.csv", index=False)

        def tab(key, fname):
            out = []
            for g, d in groups:
                for v, dd in d.groupby(key):
                    fa = dd[dd.alarm]
                    out.append({"group": g, key: v, "clean_hours": len(dd), "fa_hours": len(fa),
                                "far": dd.alarm.mean(), "share_of_group_fa": len(fa) / max(1, d.alarm.sum()),
                                **{f"share_{c}": fa[c].mean() if len(fa) else np.nan for c in COMP[:4]}})
            T = pd.DataFrame(out)
            sig4(T.copy()).to_csv(run.dir / fname, index=False)
            return T
        Tm = tab("month", "by_month.csv")
        Ts = tab("soil_band", "by_soil_temp.csv")
        Tn = tab("snowmelt", "by_snowmelt.csv")
        # per-station snowmelt proxy, all held-out stations
        ps = []
        for w, d in H.groupby("wban"):
            for v, dd in d.groupby("snowmelt"):
                ps.append({"wban": w, "station": names.get(w, w), "snowmelt": v, "clean_hours": len(dd),
                           "far": dd.alarm.mean(), "fa_hours": int(dd.alarm.sum())})
        sig4(pd.DataFrame(ps)).to_csv(run.dir / "by_snowmelt_station.csv", index=False)
        pd.set_option("display.width", 220)
        print(pd.DataFrame(crow).round(3).to_string())
        for T in (Tm, Ts, Tn):
            print(T.round(3).to_string())
        if not SMOKE:
            fig(Tm, Ts, Tn)
        run.note = "; ".join(f"{r['group']} FAR {r['far']:.3f}" for r in crow)


def fig(Tm, Ts, Tn):
    import matplotlib.pyplot as plt
    from figs.style import FULL, OI, apply, savefig
    apply()
    cols = {"Nunn CO": OI["vermillion"], "Baker NV": OI["orange"], "all held-out": OI["blue"],
            "held-out excl. Nunn+Baker": OI["grey"]}
    fig, ax = plt.subplots(1, 3, figsize=(FULL, 2.3), gridspec_kw={"width_ratios": [3, 1.3, 1]})
    for g, c in cols.items():
        d = Tm[Tm.group == g].sort_values("month")
        ax[0].plot(d.month, 100 * d.far, "o-", ms=3, lw=1, color=c, label=g)
    ax[0].axhline(5, color="k", lw=0.6, ls="--")
    ax[0].set_xticks(range(1, 13), list("JFMAMJJASOND"))
    ax[0].set_ylabel("False-alarm rate (%)")
    ax[0].legend(fontsize=6, frameon=False)
    for k, (T, key, order) in enumerate(((Ts, "soil_band", ["<=2C", "2-5C", ">5C"]), (Tn, "snowmelt", [False, True]))):
        a = ax[k + 1]
        w = 0.8 / len(cols)
        for i, (g, c) in enumerate(cols.items()):
            d = T[T.group == g].set_index(key).reindex(order)
            a.bar(np.arange(len(order)) + i * w - 0.4 + w / 2, 100 * d.far, w, color=c)
        a.axhline(5, color="k", lw=0.6, ls="--")
        a.set_xticks(range(len(order)), ["≤ 2 °C", "2–5 °C", "> 5 °C"] if key == "soil_band"
                     else ["other", "snowmelt\nproxy"], fontsize=7)
    ax[1].set_xlabel("Soil temperature, 5 cm")
    fig.tight_layout()
    savefig(fig, "e4b_far_diag")


if __name__ == "__main__":
    main()
