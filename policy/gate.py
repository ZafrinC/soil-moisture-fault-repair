"""Repair-or-abstain policies.

Per hour, given an alarm mask, the observed value y_obs, a reconstruction yhat (from the last
trusted value), the interval half-width halfw and the LOCF value (last trusted value):
  gated (proposed): on alarm, repair with yhat iff halfw <= tau_w AND |yhat - locf| <= tau_d,
                    otherwise abstain (value unresolved, NaN, sent to review)
  always_<m>      : on alarm, replace with method m's value (LOCF / RF / LGBM)
  none            : leave the observed value (missing stays missing)
  risk_aware      : conventional risk-aware policy (as in the original publication of this baseline): on an baseline-rules alarm,
                    u = |RF-nolag - LOCF|; if u <= tau_r repair with LOCF, otherwise abstain
Oracle versions use the true fault mask as the alarm mask.
Status codes: 0 untouched, 1 repaired, 2 abstained.
"""
from __future__ import annotations

import numpy as np

KEEP, REPAIR, ABSTAIN = 0, 1, 2


def gated(alarm, y_obs, yhat, halfw, locf, tau_w, tau_d):
    ok = alarm & np.isfinite(yhat) & (halfw <= tau_w) & (np.abs(yhat - locf) <= tau_d)
    status = np.where(alarm, np.where(ok, REPAIR, ABSTAIN), KEEP)
    out = np.where(status == REPAIR, yhat, np.where(status == ABSTAIN, np.nan, y_obs))
    return out, status


def always(alarm, y_obs, yrep):
    status = np.where(alarm, np.where(np.isfinite(yrep), REPAIR, ABSTAIN), KEEP)
    return np.where(status == REPAIR, yrep, np.where(status == ABSTAIN, np.nan, y_obs)), status


def none(alarm, y_obs):
    return y_obs.copy(), np.zeros(len(y_obs), int)


def risk_aware(alarm, y_obs, yrf, locf, tau_r):
    u = np.abs(yrf - locf)
    ok = alarm & np.isfinite(locf) & (u <= tau_r)
    status = np.where(alarm, np.where(ok, REPAIR, ABSTAIN), KEEP)
    out = np.where(status == REPAIR, locf, np.where(status == ABSTAIN, np.nan, y_obs))
    return out, status


def repair_metrics(out, status, truth, fault, scored) -> dict:
    """fault: bool true-fault mask; scored: bool scored-hour mask (truth eligible).
    RMSE/MAE are computed over hours with a finite output; unresolved = NaN output share."""
    def err(m):
        m = m & scored & np.isfinite(truth)
        d = out[m] - truth[m]
        fin = np.isfinite(d)
        if not fin.any():
            return np.nan, np.nan, float(m.sum()), 1.0 if m.any() else np.nan
        return (float(np.sqrt(np.mean(d[fin] ** 2))), float(np.mean(np.abs(d[fin]))), float(m.sum()),
                float(1 - fin.mean()))
    normal = ~fault
    a = err(np.ones_like(fault))
    f = err(fault)
    n = err(normal)
    fp = normal & (status == REPAIR) & scored
    dfp = out[fp] - truth[fp]
    return {"rmse_all": a[0], "mae_all": a[1], "rmse_fault": f[0], "mae_fault": f[1],
            "rmse_normal": n[0], "mae_normal": n[1], "unresolved_fault": f[3], "unresolved_all": a[3],
            "review_burden_normal": float(((status == ABSTAIN) & normal & scored).sum() / max((normal & scored).sum(), 1)),
            "fp_damage_rmse": float(np.sqrt(np.nanmean(dfp ** 2))) if np.isfinite(dfp).any() else np.nan,
            "n_fault": f[2], "n_all": a[2]}


def tune_gate(evaluate, tau_w_grid, tau_d_grid, burden_max=0.05, mae_normal_max=0.005):
    """evaluate(tau_w, tau_d) -> repair_metrics dict (pooled over development cases).
    Minimise fault-hour RMSE subject to review burden and normal-hour MAE limits."""
    rows = []
    for tw in tau_w_grid:
        for td in tau_d_grid:
            rows.append({"tau_w": tw, "tau_d": td, **evaluate(tw, td)})
    feas = [r for r in rows if r["review_burden_normal"] <= burden_max and r["mae_normal"] <= mae_normal_max
            and np.isfinite(r["rmse_fault"])]
    best = min(feas, key=lambda r: r["rmse_fault"]) if feas else min(rows, key=lambda r: r["review_burden_normal"])
    return best, rows, bool(feas)
