"""Online residual-based detection: CUSUM alone, or the proposed hybrid
(rules OR CUSUM OR cross-depth OR m consecutive ACI-interval exceedances).

The loop is causal and stateful. At hour t:
  anchor a = last hour that was finite, in range and NOT alarmed
  yhat_t   = lgbm_delta prediction from anchor a (one-step if a = t-1)
  z_t      = (y_t - yhat_t) / s(t - a, wet_t)  normalized residual, rain-conditional scale (intervals/scale.py)
  CUSUM    S+ = max(0, S+ + z - k), S- = max(0, S- - z - k), alarm if max(S+, S-) > h
           (S is capped at 2h so an alarm clears within about h/k hours after the fault ends)
  ACI      exceed_t = |z_t| > q_t; alarm if the last m hours all exceeded
           alpha_t is updated only on non-alarmed hours
  RE-ACQUISITION: once an alarm episode has lasted t_reset hours, an hour that passes the
           plausibility checks (rules, cross-depth) and is finite/in range is accepted as the
           new anchor, and CUSUM and the exceedance run are reset. Without this, a frozen anchor
           makes predictions drift away from reality (e.g. after rain), so residuals never
           return to normal and the detector locks into permanent alarm.
v2 additions (all optional; defaults reproduce v1):
  rain-aware thresholds: CUSUM threshold h_wet and exceedance run m_wet in wet hours
           (rain > 0.2 mm in the last 6 h), h and m in dry hours.
  drift:   two-sided CUSUM on drift_z_t = ((SM5 - SM10) - trailing 7-day median) / MAD
           (see detectors/drift.py); optionally held (not updated) in wet hours, when the
           wetting front legitimately separates the two depths.
Repaired values never enter history: the anchor value is always an observed reading.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from features.build import assemble
from intervals.aci import ACI

HORIZON = 336   # hours of anchored predictions computed per batch


@dataclass
class HybridConfig:
    use_rules: bool = True
    use_cusum: bool = True
    use_cross: bool = True
    use_aci: bool = True
    k: float = 0.5
    h: float = 6.0
    m: int = 3
    gamma: float = 0.005
    alpha: float = 0.10
    t_reset: int = 24
    # v2 (rain-aware thresholds + drift component); defaults reproduce v1
    h_wet: float | None = None      # CUSUM threshold in wet hours (None = h)
    m_wet: float | None = None      # exceedance run length in wet hours (None = m; inf = off)
    use_drift: bool = False
    kd: float = 1.0                 # drift CUSUM drift parameter
    hd: float = 20.0                # drift CUSUM threshold
    drift_wet_hold: bool = True     # do not update the drift CUSUM in wet hours
    gamma_int: float | None = None  # separate ACI step for the repair intervals (None = shared)


class AnchoredPredictor:
    """lgbm_delta predictions for target t given anchor a, cached per anchor."""

    def __init__(self, model, st, yobs, med5, iqr5):
        self.model, self.st, self.y, self.med5, self.iqr5 = model, st, yobs, med5, iqr5
        self.cache: dict[int, np.ndarray] = {}
        self.n = len(yobs)

    def batch(self, tpos, apos):
        X = assemble(self.st.F, self.y, tpos, apos, self.med5, self.iqr5)
        return self.y[apos] + self.model.m.predict(X)

    def one_step(self, lo, hi):
        t = np.arange(max(lo, 1), hi)
        out = np.full(self.n, np.nan)
        ok = np.isfinite(self.y[t - 1])
        out[t[ok]] = self.batch(t[ok], t[ok] - 1)
        return out

    def get(self, a, t):
        c = self.cache.get(a)
        if c is None or t - a > len(c):
            L = max(HORIZON, (t - a) + HORIZON // 2)
            tt = np.arange(a + 1, min(a + 1 + L, self.n))
            self.cache[a] = c = self.batch(tt, np.full(len(tt), a))
        return c[t - a - 1]


def run_online(pred: AnchoredPredictor, p1: np.ndarray, lo: int, hi: int, scale: np.ndarray,
               cal_scores: np.ndarray, cfg: HybridConfig, rules_alarm: np.ndarray,
               cross_alarm: np.ndarray, a0: int, wet: np.ndarray | None = None,
               drift_z: np.ndarray | None = None) -> dict:
    y = pred.y
    n = hi - lo
    alarm = np.zeros(n, dtype=bool)
    yhat = np.full(n, np.nan)
    gap = np.zeros(n, dtype=int)
    halfw = np.full(n, np.nan)
    comp = np.zeros((n, 5), dtype=bool)    # rules, cusum, cross, aci, drift
    aci = ACI(cal_scores, cfg.alpha, cfg.gamma)
    aci_int = aci if cfg.gamma_int is None else ACI(cal_scores, cfg.alpha, cfg.gamma_int)
    qint = np.full(n, np.nan)
    scl = np.full(n, np.nan)
    zs = np.full(n, np.nan)
    sp = sm = 0.0
    run_ex = 0
    ep = 0            # length of the current alarm episode
    a = a0
    h_wet = cfg.h if cfg.h_wet is None else cfg.h_wet
    m_wet = cfg.m if cfg.m_wet is None else cfg.m_wet
    cap = 2 * max(cfg.h, h_wet if np.isfinite(h_wet) else cfg.h)
    dp = dm = 0.0
    capd = 2 * cfg.hd
    for i, t in enumerate(range(lo, hi)):
        g = t - a
        yh = p1[t] if g == 1 else (pred.get(a, t) if a >= 0 else np.nan)
        yhat[i], gap[i] = yh, g
        w = bool(wet[t]) if wet is not None else False
        s = scale[int(w), min(max(g, 1), scale.shape[1] - 1)]
        q = aci.q()
        qint[i] = aci_int.q()
        halfw[i] = qint[i] * s
        scl[i] = s
        yt = y[t]
        fin = np.isfinite(yt) and 0.0 <= yt <= 1.0
        z = (yt - yh) / s if (fin and np.isfinite(yh)) else np.nan
        exceed = bool(np.isfinite(z) and abs(z) > q)
        zs[i] = z
        c_alarm = False
        if cfg.use_cusum and np.isfinite(z):
            sp = min(max(0.0, sp + z - cfg.k), cap)
            sm = min(max(0.0, sm - z - cfg.k), cap)
            c_alarm = max(sp, sm) > (h_wet if w else cfg.h)
        run_ex = run_ex + 1 if exceed else 0
        x_alarm = cfg.use_aci and run_ex >= (m_wet if w else cfg.m)
        f_alarm = False
        if cfg.use_drift:
            zd = drift_z[t]
            if np.isfinite(zd) and fin and not (w and cfg.drift_wet_hold):
                dp = min(max(0.0, dp + zd - cfg.kd), capd)
                dm = min(max(0.0, dm - zd - cfg.kd), capd)
            f_alarm = max(dp, dm) > cfg.hd
        r_alarm = cfg.use_rules and rules_alarm[t]
        d_alarm = cfg.use_cross and cross_alarm[t]
        al = bool(r_alarm or c_alarm or x_alarm or d_alarm or f_alarm)
        if al and ep >= cfg.t_reset and fin and not r_alarm and not d_alarm:
            al = False                      # re-acquire: accept y_t as the new anchor
            sp = sm = dp = dm = 0.0
            run_ex = 0
            c_alarm = x_alarm = f_alarm = False
        ep = ep + 1 if al else 0
        alarm[i] = al
        comp[i] = (r_alarm, c_alarm, d_alarm, x_alarm, f_alarm)
        if not al and fin:
            if np.isfinite(z):
                aci.update(exceed)
                if aci_int is not aci:
                    aci_int.update(bool(abs(z) > qint[i]))
            a = t
    return {"alarm": alarm, "yhat": yhat, "gap": gap, "halfw": halfw, "components": comp,
            "q_int": qint, "scale": scl, "z": zs}
