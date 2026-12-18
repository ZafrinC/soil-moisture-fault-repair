"""B11 part A analyses from the hourly records (evaluation only; frozen r2; nothing tuned or selected).

Usage: python -m experiments.b11_analyze

Inputs: experiments/b11_hourly caches (held-out: hybrid-v2 pipeline; fresh: hybrid-v2 and hybrid-v3), E4
detection_counts.pkl (per-seed SD).
A1  interval coverage of the ACI repair interval (gamma_int 0.001): clean truth in [yhat - hw, yhat + hw], and
    mean width 2 hw, for subsets of scored hours: all, uncorrupted, true fault, detected fault (fault & alarm),
    repaired fault (gated status REPAIR), abstained fault (gated status ABSTAIN), false-alarm (clean & alarm).
    -> a1_interval_subsets.csv
A2  fault-hour RMSE of every policy under three conventions:
      policy_specific  the convention used in the paper (policy/gate.repair_metrics): RMSE over the fault hours
                       where that policy produced a value; unresolved hours are reported separately as the
                       unresolved fraction (so hour sets differ between policies)
      excluded         identical hour set: fault hours where EVERY compared realistic policy produced a value
      locf_filled      identical hour set: every unresolved hour (abstained, or missing and kept) is filled with
                       that policy's last trusted value (irrigation/fallback.py: last earlier hour the policy
                       kept, finite and in range); hours with no trusted history are dropped for all policies
    -> a2_rmse_conventions.csv
    Gate sweep (evaluation only; the frozen point tau_w 0.02, tau_d 0.01 is marked): risk-coverage grid over
    (tau_w, tau_d) -> a2_gate_grid.csv; variants uncertainty-only (tau_d = inf, sweep tau_w), agreement-only
    (tau_w = inf, sweep tau_d), combined (tau_w, tau_d) = c (0.02, 0.01), compared at matched unresolved
    fault-hour fractions by linear interpolation -> a2_gate_variants.csv, a2_gate_matched.csv;
    figs/b11_risk_coverage.
A3  matched-FAR analysis, NOT used for selection: thresholds set on the HELD-OUT data so that pooled held-out FAR
    = 2% and 5%. CUSUM (threshold h x multiplier) and the hybrid residual part (h_dry, h_wet x multiplier; the
    rule and cross-depth components stay on) are swept on a grid and interpolated linearly in FAR between the
    bracketing grid points; Isolation Forest and LSTM-AE thresholds are the exact clean-hour score quantiles.
    -> a3_matched_far.csv, a3_sweep_curves.csv
    Per-seed SD (Table II detectors, held-out, 5 test seeds, stations and windows pooled per seed)
    -> a3_per_seed.csv
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from experiments.b11_hourly import CUSUM_MULT, HYB_MULT
from experiments.common import ROOT, Run, require_frozen
from experiments.e_recon_dev import sig4
from experiments.pipeline import detection_metrics, finalize
from faults import test_family as XF
from irrigation.fallback import last_trusted
from policy.gate import ABSTAIN, KEEP, REPAIR

TAU_W, TAU_D = 0.02, 0.01
REALISTIC_HO = ["none", "always_locf", "always_rf", "always_lgbm", "risk_aware", "gated_lgbm_aci"]
ORACLE_HO = ["oracle_locf", "oracle_rf", "oracle_lgbm", "oracle_gated"]
REALISTIC_FR = ["none", "always_locf", "risk_aware", "gated_lgbm_aci", "gated_v3"]
ORACLE_FR = ["oracle_lgbm", "oracle_gated"]


def parts_dir(s):
    return sorted((ROOT / f"results/b11_hourly_{s}").glob("_parts_*"))[-1]


def load(s):
    for f in sorted(parts_dir(s).glob("*.pkl")):
        with open(f, "rb") as fh:
            yield f.stem, pickle.load(fh)


def segkey(H):
    return H.window.astype(int) * 1000 + H.seed.astype(int)


def filled(H, pol):
    """policy output with unresolved (NaN) hours replaced by the policy's last trusted value, per segment."""
    out = H[f"out_{pol}"].to_numpy(float).copy()
    st = H[f"st_{pol}"].to_numpy()
    obs = H.obs.to_numpy(float)
    k = segkey(H).to_numpy()
    fill = np.full(len(H), np.nan)
    for v in np.unique(k):
        m = k == v
        fill[m] = last_trusted(obs[m], st[m])
    return np.where(np.isfinite(out), out, fill)


# ---------------------------------------------------------------- A1
SUBSETS = ["all", "uncorrupted", "true_fault", "detected_fault", "repaired_fault", "abstained_fault", "false_alarm"]


def a1_rows(H, set_, tag, sfx, gate_col):
    ok = H.scored.to_numpy() & np.isfinite(H.truth.to_numpy(float))
    lab = H.label.to_numpy() > 0
    al = H[f"alarm{sfx}"].to_numpy()
    st = H[f"st_{gate_col}"].to_numpy()
    yh, hw = H[f"yhat{sfx}"].to_numpy(float), H[f"halfw{sfx}"].to_numpy(float)
    inside = np.abs(H.truth.to_numpy(float) - yh) <= hw
    fin = np.isfinite(yh) & np.isfinite(hw)
    sub = {"all": ok, "uncorrupted": ok & ~lab, "true_fault": ok & lab, "detected_fault": ok & lab & al,
           "repaired_fault": ok & lab & (st == REPAIR), "abstained_fault": ok & lab & (st == ABSTAIN),
           "false_alarm": ok & ~lab & al}
    return {k: (int(m.sum()), int((m & fin).sum()), int((m & fin & inside).sum()), float(np.nansum(2 * hw[m & fin])))
            for k, m in sub.items()}


# ---------------------------------------------------------------- A2 helpers
def rmse(d):
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else np.nan


def gate_eval(G, tw, td):
    """Gated policy on pooled hours G (dict of arrays over scored hours with finite truth) for thresholds."""
    rep = G["alarm"] & np.isfinite(G["yhat"]) & (G["hw"] <= tw) & (G["dloc"] <= td)
    out = np.where(G["alarm"], np.where(rep, G["yhat"], np.nan), G["obs"])
    f = G["fault"]
    e = out - G["truth"]
    unres = ~np.isfinite(out)
    fill = np.where(unres, G["fill"], out)
    ef = fill - G["truth"]
    nm = ~f
    return {"tau_w": tw, "tau_d": td, "rmse_fault": rmse(e[f]), "unresolved_fault": float(unres[f].mean()),
            "rmse_fault_locf_filled": rmse(ef[f]), "repaired_fault_share": float((rep & f).mean() / max(f.mean(), 1e-12)),
            "review_burden_normal": float((G["alarm"] & ~rep & nm).sum() / max(nm.sum(), 1)),
            "mae_normal": float(np.nanmean(np.abs(e[nm])))}


def interp_at(curve, x, xcol="unresolved_fault", ycols=("rmse_fault", "rmse_fault_locf_filled")):
    c = curve.dropna(subset=[xcol]).sort_values(xcol).drop_duplicates(xcol)
    xs = c[xcol].to_numpy()
    if not len(xs) or x < xs.min() - 1e-12 or x > xs.max() + 1e-12:
        return {y: np.nan for y in ycols}
    return {y: float(np.interp(x, xs, c[y].to_numpy())) for y in ycols}


# ---------------------------------------------------------------- A3 helpers
def mask_bit(m, j):
    return ((m >> j) & 1).astype(bool)


def far_interp(curve, target, cols=("recall", "precision", "f1", "macro_f1")):
    c = curve.sort_values("far")
    xs = c.far.to_numpy()
    if target < xs.min() or target > xs.max():
        return {"reachable": False, **{k: np.nan for k in cols}, "lo_point": "", "hi_point": ""}
    i = int(np.searchsorted(xs, target))
    i = min(max(i, 1), len(xs) - 1)
    a, b = c.iloc[i - 1], c.iloc[i]
    w = 0.0 if b.far == a.far else (target - a.far) / (b.far - a.far)
    return {"reachable": True, **{k: float(a[k] + w * (b[k] - a[k])) for k in cols},
            "lo_point": f"{a.setting} (FAR {a.far:.4f})", "hi_point": f"{b.setting} (FAR {b.far:.4f})"}


def main() -> None:
    F = require_frozen()
    from figs.style import FULL, OI, apply, savefig
    with Run("b11_analyze", "python -m experiments.b11_analyze") as run:
        A1 = {}
        GH = {"heldout": [], "fresh_v2": [], "fresh_v3": []}
        conv_rows = []
        det_acc = {}
        if_clean, ae_clean = [], []
        recs_cache = {}
        types = XF.TYPES
        # ------------------------------------------------ pass over held-out stations
        for wban, P in load("heldout"):
            H = P["hourly"]
            types = tuple(P["types"])
            for k, v in a1_rows(H, "heldout", "v2", "", "gated_lgbm_aci").items():
                acc = A1.setdefault(("heldout", "hybrid-v2"), {}).setdefault(k, [0, 0, 0, 0.0])
                for j in range(4):
                    acc[j] += v[j]
            ok = H.scored.to_numpy() & np.isfinite(H.truth.to_numpy(float))
            Hs = H[ok]
            GH["heldout"].append({"alarm": Hs.alarm.to_numpy(), "yhat": Hs.yhat.to_numpy(float),
                                  "hw": Hs.halfw.to_numpy(float), "dloc": np.abs(Hs.yhat.to_numpy(float) - Hs.locf.to_numpy(float)),
                                  "obs": Hs.obs.to_numpy(float), "truth": Hs.truth.to_numpy(float),
                                  "fault": Hs.label.to_numpy() > 0,
                                  "fill": last_trusted_seg(H, "alarm")[ok]})
            pols = REALISTIC_HO + ORACLE_HO
            conv_rows.append(conv_block(H, ok, pols, wban))
            # A3: detection counts per grid setting, per segment
            recs = pd.DataFrame(P["recs"])
            for (win, seed), g in H.groupby(["window", "seed"], sort=False):
                rr = recs[(recs.window == win) & (recs.seed == seed)]
                lo = int(rr.lo.iloc[0]) if len(rr) else 0
                rl = rr.to_dict("records")
                lab, sc = g.label.to_numpy(), g.scored.to_numpy()
                cm, hm = g.cusum_mask.to_numpy(), g.hyb_mask.to_numpy()
                for j, mlt in enumerate(CUSUM_MULT):
                    det_acc.setdefault(("cusum", f"h x{mlt:g}"), []).append(detection_metrics(mask_bit(cm, j), lab, sc, types, rl, lo))
                for j, mlt in enumerate(HYB_MULT + ["off"]):
                    det_acc.setdefault(("hybrid residual part", f"h x{mlt:g}" if mlt != "off" else "residual off"),
                                       []).append(detection_metrics(mask_bit(hm, j), lab, sc, types, rl, lo))
                clean = sc & (lab == 0)
                if_clean.append(g.if_score.to_numpy()[clean])
                ae_clean.append(g.ae_score.to_numpy()[clean])
                recs_cache[(wban, win, seed)] = (rl, lo)
            P = H = None
        # ------------------------------------------------ IF / LSTM-AE exact matched thresholds (second pass)
        ifc, aec = np.concatenate(if_clean), np.concatenate(ae_clean)
        thr = {("isolation forest", t): float(np.quantile(ifc, 1 - t)) for t in (0.02, 0.05)}
        thr.update({("lstm autoencoder", t): float(np.quantile(aec, 1 - t)) for t in (0.02, 0.05)})
        learned_acc = {}
        for wban, P in load("heldout"):
            H = P["hourly"]
            for (win, seed), g in H.groupby(["window", "seed"], sort=False):
                rl, lo = recs_cache[(wban, win, seed)]
                lab, sc, miss = g.label.to_numpy(), g.scored.to_numpy(), g.missing.to_numpy()
                for (d, t), th in thr.items():
                    s = g.if_score.to_numpy() if d == "isolation forest" else g.ae_score.to_numpy()
                    learned_acc.setdefault((d, t), []).append(detection_metrics(miss | (s > th), lab, sc, types, rl, lo))
            P = H = None
        # ------------------------------------------------ fresh
        for wban, P in load("fresh"):
            H = P["hourly"]
            for tag, sfx, gc_ in (("hybrid-v2", "", "gated_lgbm_aci"), ("hybrid-v3", "_v3", "gated_v3")):
                for k, v in a1_rows(H, "fresh", tag, sfx, gc_).items():
                    acc = A1.setdefault(("fresh", tag), {}).setdefault(k, [0, 0, 0, 0.0])
                    for j in range(4):
                        acc[j] += v[j]
            ok = H.scored.to_numpy() & np.isfinite(H.truth.to_numpy(float))
            Hs = H[ok]
            for key, sfx in (("fresh_v2", ""), ("fresh_v3", "_v3")):
                GH[key].append({"alarm": Hs[f"alarm{sfx}"].to_numpy(), "yhat": Hs[f"yhat{sfx}"].to_numpy(float),
                                "hw": Hs[f"halfw{sfx}"].to_numpy(float),
                                "dloc": np.abs(Hs[f"yhat{sfx}"].to_numpy(float) - Hs[f"locf{sfx}"].to_numpy(float)),
                                "obs": Hs.obs.to_numpy(float), "truth": Hs.truth.to_numpy(float),
                                "fault": Hs.label.to_numpy() > 0, "fill": last_trusted_seg(H, f"alarm{sfx}")[ok]})
            conv_rows.append(conv_block(H, ok, REALISTIC_FR + ORACLE_FR, wban, set_="fresh"))
            P = H = None

        # ------------------------------------------------ A1 output
        rows = []
        for (s, det), d in A1.items():
            for k in SUBSETS:
                n, nf, nin, wsum = d[k]
                rows.append({"set": s, "detector": det, "subset": k, "hours": n, "hours_with_interval": nf,
                             "coverage": nin / nf if nf else np.nan, "mean_width": wsum / nf if nf else np.nan})
        A1o = pd.DataFrame(rows)
        sig4(A1o).to_csv(run.dir / "a1_interval_subsets.csv", index=False)
        print(A1o.round(4).to_string())

        # ------------------------------------------------ A2 conventions
        C = pd.concat(conv_rows, ignore_index=True)
        out = []
        for s, d in C.groupby("set"):
            real = REALISTIC_HO if s == "heldout" else REALISTIC_FR
            orac = ORACLE_HO if s == "heldout" else ORACLE_FR
            allp = real + orac
            f = d.fault.to_numpy()
            excl_real = f & np.all([np.isfinite(d[f"o_{p}"]) for p in real], axis=0)
            excl_all = f & np.all([np.isfinite(d[f"o_{p}"]) for p in allp], axis=0)
            fill_ok = f & np.all([np.isfinite(d[f"f_{p}"]) for p in allp], axis=0)
            for p in allp:
                e = d[f"o_{p}"].to_numpy() - d.truth.to_numpy()
                ef = d[f"f_{p}"].to_numpy() - d.truth.to_numpy()
                out.append({"set": s, "policy": p, "oracle": p in orac,
                            "rmse_policy_specific": rmse(e[f]), "n_policy_specific": int((f & np.isfinite(e)).sum()),
                            "unresolved_fault": float(1 - np.isfinite(e[f]).mean()),
                            "rmse_excluded_realistic_set": rmse(e[excl_real]) if p in real else np.nan,
                            "n_excluded_realistic_set": int(excl_real.sum()),
                            "rmse_excluded_all_set": rmse(e[excl_all]), "n_excluded_all_set": int(excl_all.sum()),
                            "rmse_locf_filled": rmse(ef[fill_ok]), "n_locf_filled": int(fill_ok.sum())})
        A2c = pd.DataFrame(out)
        sig4(A2c).to_csv(run.dir / "a2_rmse_conventions.csv", index=False)
        print(A2c.round(5).to_string())

        # ------------------------------------------------ A2 gate sweeps
        grid_rows, var_rows, match_rows = [], [], []
        TW = [0.005, 0.0075, 0.01, 0.0125, 0.015, 0.0175, 0.02, 0.025, 0.03, 0.04, 0.06, 0.1, np.inf]
        TD = [0.001, 0.0025, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.02, 0.03, 0.05, 0.1, np.inf]
        figdat = {}
        for key, lst in GH.items():
            if not lst:
                continue
            G = {k: np.concatenate([x[k] for x in lst]) for k in lst[0]}
            for tw in TW:
                for td in TD:
                    r = gate_eval(G, tw, td)
                    grid_rows.append({"set": key, **r, "frozen_point": tw == TAU_W and td == TAU_D})
            al = G["alarm"]
            qw = np.unique(np.quantile(G["hw"][al & np.isfinite(G["hw"])], np.linspace(0, 1, 61)))
            qd = np.unique(np.quantile(G["dloc"][al & np.isfinite(G["dloc"])], np.linspace(0, 1, 61)))
            curves = {"uncertainty-only (tau_w)": [gate_eval(G, tw, np.inf) for tw in list(qw) + [np.inf]],
                      "agreement-only (tau_d)": [gate_eval(G, np.inf, td) for td in list(qd) + [np.inf]],
                      "combined c x (0.02, 0.01)": [gate_eval(G, c * TAU_W, c * TAU_D) for c in
                                                    list(np.geomspace(0.05, 30, 60)) + [np.inf]]}
            frozen = gate_eval(G, TAU_W, TAU_D)
            figdat[key] = (curves, frozen)
            for v, cl in curves.items():
                for r in cl:
                    var_rows.append({"set": key, "variant": v, **r})
                cdf = pd.DataFrame(cl)
                for tgt in sorted({0.02, 0.05, round(frozen["unresolved_fault"], 4), 0.10, 0.20}):
                    match_rows.append({"set": key, "variant": v, "unresolved_fault": tgt,
                                       "matched_to_frozen": abs(tgt - round(frozen["unresolved_fault"], 4)) < 1e-12,
                                       **interp_at(cdf, tgt)})
            match_rows.append({"set": key, "variant": "FROZEN gate (tau_w 0.02, tau_d 0.01)",
                               "unresolved_fault": frozen["unresolved_fault"], "matched_to_frozen": True,
                               "rmse_fault": frozen["rmse_fault"], "rmse_fault_locf_filled": frozen["rmse_fault_locf_filled"]})
        sig4(pd.DataFrame(grid_rows)).to_csv(run.dir / "a2_gate_grid.csv", index=False)
        sig4(pd.DataFrame(var_rows)).to_csv(run.dir / "a2_gate_variants.csv", index=False)
        M = pd.DataFrame(match_rows)
        sig4(M).to_csv(run.dir / "a2_gate_matched.csv", index=False)
        print(M.round(5).to_string())
        fig_rc(figdat, FULL, OI, apply, savefig)

        # ------------------------------------------------ A3 matched FAR
        curves = []
        for (d, setting), cl in det_acc.items():
            m = finalize(cl, types)
            curves.append({"detector": d, "setting": setting, **{k: m[k] for k in ("far", "precision", "recall", "f1", "macro_f1")}})
        CV = pd.DataFrame(curves)
        sig4(CV.copy()).to_csv(run.dir / "a3_sweep_curves.csv", index=False)
        res = []
        for d, c in CV.groupby("detector"):
            for t in (0.02, 0.05):
                res.append({"analysis": "matched-FAR analysis, not used for selection", "detector": d,
                            "target_far": t, "method": "linear interpolation between grid points", **far_interp(c, t)})
        for (d, t), cl in learned_acc.items():
            m = finalize(cl, types)
            res.append({"analysis": "matched-FAR analysis, not used for selection", "detector": d, "target_far": t,
                        "method": f"exact clean-hour score quantile (realised FAR {m['far']:.4f})", "reachable": True,
                        **{k: m[k] for k in ("recall", "precision", "f1", "macro_f1")}})
        R3 = pd.DataFrame(res)
        sig4(R3).to_csv(run.dir / "a3_matched_far.csv", index=False)
        print(R3.round(4).to_string())

        # ------------------------------------------------ A3 per-seed SD (E4 Table II detectors)
        Dt = pd.read_pickle(ROOT / "results/e4_faults/latest/detection_counts.pkl")
        Dt = Dt[Dt.role == "heldout"]
        ps = []
        for (d, s), g in Dt.groupby(["detector", "seed"]):
            m = finalize(list(g.counts), types)
            ps.append({"detector": d, "seed": s, **{k: m[k] for k in ("far", "precision", "recall", "f1", "macro_f1")}})
        PS = pd.DataFrame(ps)
        agg = PS.groupby("detector")[["far", "precision", "recall", "f1", "macro_f1"]].agg(["mean", "std"])
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        agg = agg.reset_index()
        agg["n_seeds"] = PS.groupby("detector").size().values
        sig4(agg).to_csv(run.dir / "a3_per_seed.csv", index=False)
        sig4(PS).to_csv(run.dir / "a3_per_seed_values.csv", index=False)
        print(agg.round(4).to_string())
        run.note = "A1/A2/A3 tables written"


def last_trusted_seg(H, alarm_col):
    """Last trusted value (earlier non-alarmed finite hour) per segment, for every hour of H."""
    st = np.where(H[alarm_col].to_numpy(), ABSTAIN, KEEP)
    obs = H.obs.to_numpy(float)
    k = segkey(H).to_numpy()
    out = np.full(len(H), np.nan)
    for v in np.unique(k):
        m = k == v
        out[m] = last_trusted(obs[m], st[m])
    return out


def conv_block(H, ok, pols, wban, set_="heldout"):
    d = pd.DataFrame({"set": set_, "wban": wban, "truth": H.truth.to_numpy(float)[ok],
                      "fault": (H.label.to_numpy() > 0)[ok]})
    for p in pols:
        d[f"o_{p}"] = H[f"out_{p}"].to_numpy(float)[ok]
        d[f"f_{p}"] = filled(H, p)[ok]
    return d


def fig_rc(figdat, FULL, OI, apply, savefig):
    import matplotlib.pyplot as plt
    apply()
    keys = [k for k in ("heldout", "fresh_v3") if k in figdat]
    fig, ax = plt.subplots(1, len(keys), figsize=(FULL, 2.2), sharey=True)
    ax = np.atleast_1d(ax)
    col = {"uncertainty-only (tau_w)": OI["blue"], "agreement-only (tau_d)": OI["orange"],
           "combined c x (0.02, 0.01)": OI["vermillion"]}
    lab = {"uncertainty-only (tau_w)": r"uncertainty only ($\tau_w$)", "agreement-only (tau_d)": r"agreement only ($\tau_d$)",
           "combined c x (0.02, 0.01)": r"combined, $c\,(\tau_w,\tau_d)$"}
    for a, k in zip(ax, keys):
        curves, fr = figdat[k]
        for v, cl in curves.items():
            c = pd.DataFrame(cl).sort_values("unresolved_fault")
            a.plot(100 * c.unresolved_fault, c.rmse_fault, color=col[v], lw=1.0, label=lab[v])
            a.plot(100 * c.unresolved_fault, c.rmse_fault_locf_filled, color=col[v], lw=0.8, ls="--")
        a.plot(100 * fr["unresolved_fault"], fr["rmse_fault"], "k*", ms=7, label="frozen operating point")
        a.plot(100 * fr["unresolved_fault"], fr["rmse_fault_locf_filled"], "k*", ms=7, mfc="none")
        a.set_xlabel("Unresolved fault hours (%)")
        a.text(0.03, 0.97, {"heldout": "held-out (hybrid-v2)", "fresh_v3": "fresh (hybrid-v3)"}[k],
               transform=a.transAxes, fontsize=7, va="top")      # panel label (no titles inside plots)
        a.set_xlim(0, 40)
    ax[0].set_ylabel("Fault-hour RMSE (m$^3$ m$^{-3}$)")
    ax[-1].legend(fontsize=6.5, loc="upper right", frameon=False)
    ax[0].text(0.02, 0.03, "solid: unresolved excluded; dashed: filled with last trusted value",
               transform=ax[0].transAxes, fontsize=6, style="italic")
    fig.tight_layout()
    savefig(fig, "b11_risk_coverage")


if __name__ == "__main__":
    main()
