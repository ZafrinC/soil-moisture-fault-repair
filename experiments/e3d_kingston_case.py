"""E3d: real-fault case study at Kingston RI (54797), June-August 2024.
REAL, UNLABELLED ANOMALIES: QUALITATIVE. No fault is injected and nothing is tuned; there is no
ground truth, so no detection score is computed.

Usage: python -m experiments.e3d_kingston_case

The frozen hybrid-v2 detector and the gate run online on Kingston's raw data, using the same
test-window segments as the main experiments (May-Jun and Jul-Aug 2024, the same 24 h warm-up),
so the detector state is exactly what E3/E4 saw. Candidate anomalies are found with a simple
rule-free description of the data (not the detector):
  two_depth    |dSM5| >= 0.02 and |dSM10| >= 0.02 in the same hour (either sign: in August both
               depths jump towards a common value), < 0.2 mm rain in the previous 6 h
  sm5_jump     |dSM5| >= 0.05 in 1 h, < 0.2 mm rain in the previous 6 h, not a two_depth event
For each event: detected (any alarm within 0-48 h), delay to the first alarm (h), alarm
components firing in that span, and the gate's decision on the alarmed hours there (repair
vs abstain). "Episode" = from the event to the next opposite-sign event within 7 days (the
level the sensor jumped to), with alarm share and gate decisions over the episode.
Outputs: results/e3d_kingston_case/<ts>/{events,episodes,hourly}.csv; figs/e3d_kingston_case.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.e4_faults import gate_params
from experiments.e_recon_dev import sig4
from experiments.heldout import HeldoutRun, dev_stations, load_station, segments, setup
from experiments.pipeline import Context, Segment, policies
from policy.gate import ABSTAIN, KEEP, REPAIR

W = "54797"
A, B = pd.Timestamp("2024-06-01"), pd.Timestamp("2024-09-01")
COMP = ["rules", "cusum", "cross", "aci", "drift"]
LABEL = "real, unlabelled anomalies: qualitative"


def main():
    F = setup()
    with HeldoutRun("e3d_kingston_case") as run:
        ctx = Context(F, dev_stations(), with_cqr=False)
        gate, riskaware = gate_params(F)
        st = load_station(W)
        hs = []
        for spec in segments(st, "heldout"):
            t = st.df.index
            if t[spec.hi - 1] < A or t[spec.lo] >= B:
                continue
            seg = Segment(ctx, W, st.df, st.y.copy(), spec.lo, spec.hi, gamma_int=F["intervals"]["aci_gamma_int"])
            out, status = policies(seg, gate, riskaware)["gated_lgbm_aci"]
            pos = np.arange(spec.lo, spec.hi)
            h = pd.DataFrame({"time": t[pos], "window": spec.window, "scored": spec.scored, "sm5": st.y[pos],
                              "sm10": st.df.SOIL_MOISTURE_10.where(st.df.elig_sm10).to_numpy(float)[pos],
                              "rain": st.df.P_CALC.to_numpy(float)[pos], "rain6": seg.rain6[pos],
                              "alarm": seg.alarm, "yhat": seg.yhat, "halfw": seg.halfw, "gap": seg.gap,
                              "gated_out": out, "status": status})
            for j, c in enumerate(COMP):
                h[f"c_{c}"] = seg.o["components"][:, j]
            hs.append(h)
        H = pd.concat(hs, ignore_index=True)
        H = H[(H.time >= A) & (H.time < B)].reset_index(drop=True)
        H.insert(0, "analysis", LABEL)
        H.to_csv(run.dir / "hourly.csv", index=False)

        d5, d10 = H.sm5.diff(), H.sm10.diff()
        dry = H.rain6.fillna(0) < 0.2
        two = dry & (d5.abs() >= 0.02) & (d10.abs() >= 0.02)
        jump = dry & (d5.abs() >= 0.05) & ~two
        ev = [(i, "sm5_jump") for i in np.flatnonzero(jump)] + [(i, "two_depth") for i in np.flatnonzero(two)]
        ev.sort()
        rows = []
        for i, kind in ev:
            span = H.iloc[i:i + 49]
            al = np.flatnonzero(span.alarm.to_numpy())
            rows.append({"time": H.time[i], "kind": kind, "d_sm5": d5[i], "d_sm10": d10[i],
                         "detected_48h": bool(len(al)), "delay_h": int(al[0]) if len(al) else np.nan,
                         "components": "+".join(c for c in COMP if span[f"c_{c}"].any()) or "-",
                         "alarmed_h_48h": int(span.alarm.sum()), "repair_h": int((span.status == REPAIR).sum()),
                         "abstain_h": int((span.status == ABSTAIN).sum())})
        E = pd.DataFrame(rows)
        E.insert(0, "analysis", LABEL)
        sig4(E.copy()).to_csv(run.dir / "events.csv", index=False)

        # episodes: an sm5_jump and the next opposite-sign sm5_jump within 7 days
        J = E[E.kind == "sm5_jump"].reset_index(drop=True)
        ep, used = [], set()
        for k, r in J.iterrows():
            if k in used:
                continue
            nxt = J[(J.index > k) & (np.sign(J.d_sm5) != np.sign(r.d_sm5)) & (J.time <= r.time + pd.Timedelta(days=7))]
            end = nxt.time.iloc[0] if len(nxt) else r.time + pd.Timedelta(hours=1)
            if len(nxt):
                used.add(nxt.index[0])
            s = H[(H.time >= r.time) & (H.time < end)]
            ep.append({"start": r.time, "end": end, "hours": len(s), "jump": r.d_sm5, "returned": bool(len(nxt)),
                       "alarm_share": s.alarm.mean(), "first_alarm_delay_h": r.delay_h,
                       "repair_h": int((s.status == REPAIR).sum()), "abstain_h": int((s.status == ABSTAIN).sum()),
                       "keep_h": int((s.status == KEEP).sum())})
        P = pd.DataFrame(ep)
        P.insert(0, "analysis", LABEL)
        sig4(P.copy()).to_csv(run.dir / "episodes.csv", index=False)
        sc = H[H.scored]
        print(E.drop(columns="analysis").to_string())
        print(P.drop(columns="analysis").round(3).to_string())
        print(f"scored hours {len(sc)}; alarmed {sc.alarm.mean():.3f}; repaired {(sc.status == REPAIR).mean():.3f}; "
              f"abstained {(sc.status == ABSTAIN).mean():.3f}")
        fig(H, E)
        run.note = (f"{LABEL}; {len(E)} events, detected within 48 h {int(E.detected_48h.sum()) if len(E) else 0}; "
                    f"alarmed share {sc.alarm.mean():.3f}")


def redraw():
    from experiments.common import ROOT
    d = ROOT / "results/e3d_kingston_case/latest"
    fig(pd.read_csv(d / "hourly.csv", parse_dates=["time"]), pd.read_csv(d / "events.csv", parse_dates=["time"]))


def fig(H, E):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from figs.style import FULL, OI, apply, savefig
    apply()
    t = pd.to_datetime(H.time)
    H_IN = 2.4   # native paper size 7.16 x 2.4 in (included with width=\\textwidth only)
    fig, ax = plt.subplots(3, 1, figsize=(FULL, H_IN), sharex=True, layout="constrained",
                           gridspec_kw={"height_ratios": [1.9, 0.5, 1.15]})
    fig.get_layout_engine().set(h_pad=0.01, w_pad=0.01, hspace=0.0)
    a = ax[0]
    ab = (H.status == ABSTAIN).to_numpy()
    a.fill_between(t, 0, 1, where=ab, transform=a.get_xaxis_transform(), color=OI["grey"], alpha=0.25, lw=0,
                   step="mid", label="unresolved (abstain)")
    a.plot(t, H.sm10, color=OI["blue"], lw=0.7, label="SM10 (raw)")
    a.plot(t, H.sm5, color=OI["vermillion"], lw=0.7, label="SM5 (raw)")
    rep = H.status == REPAIR
    a.plot(t[rep], H.gated_out[rep], ".", ms=1.8, color=OI["green"], label="repaired value")
    for kind, mk in (("sm5_jump", "v"), ("two_depth", "D")):
        e = E[E.kind == kind]
        if len(e):
            yv = H.set_index("time").sm5.reindex(e.time)
            a.plot(e.time, yv + 0.012, mk, ms=2.5, mfc="none", mec="k", mew=0.6,
                   label="SM5 jump (no rain)" if kind == "sm5_jump" else "two-depth spike")
    a.set_ylabel("SM (m$^3$ m$^{-3}$)")
    a.legend(fontsize=6, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.97), frameon=False,
             handlelength=1.5, columnspacing=1.2, borderpad=0.1)
    a.text(0.005, 0.03, "Real, unlabeled anomalies: qualitative", transform=a.transAxes, fontsize=6,
           va="bottom", style="italic")
    ax[1].bar(t, H.rain, width=1 / 24, color=OI["skyblue"])
    ax[1].set_ylabel("Rain\n(mm h$^{-1}$)", fontsize=6)
    ax[1].tick_params(axis="y", labelsize=6)
    a.tick_params(axis="y", labelsize=6)
    a.set_ylabel("SM (m$^3$ m$^{-3}$)", fontsize=7)
    r = ax[2]
    # drift is disabled in the frozen config (never fires), so it is not drawn
    shown = [c for c in COMP if c != "drift"] + ["alarm"]
    labels = {"rules": "rules", "cusum": "CUSUM", "cross": "cross-depth", "aci": "ACI exceed.", "alarm": "any alarm"}
    for j, c in enumerate(shown):
        col = f"c_{c}" if c != "alarm" else "alarm"
        m = H[col].to_numpy(bool)
        r.plot(t[m], np.full(m.sum(), j), "|", ms=3, color="k" if c == "alarm" else OI["orange"])
    r.set_yticks(range(len(shown)), [labels[c] for c in shown], fontsize=5.5)
    r.set_ylim(-0.7, len(shown) - 0.3)
    r.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
    r.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    r.tick_params(axis="x", labelsize=6.5)
    fig.align_ylabels(ax)
    from figs.style import FIG_DIR
    for ext in ("pdf", "png"):          # exact native size: no bbox cropping
        fig.savefig(FIG_DIR / f"e3d_kingston_case.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    redraw() if "--fig-only" in sys.argv else main()
