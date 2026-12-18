"""Shared scoring engine: development-fitted models + the online detector/interval/gate loop.

# ROLE: tuning
(Used by development tuning AND by held-out scripts, so it must never reference the test fault
family; the caller injects faults and passes the corrupted series in.)

Context(F)      fits everything on the 5 development stations (train split) and calibrates on the
                development calibrate split, with hyperparameters from F (frozen.yaml, or the
                provisional dict used by development tuning).
run_segment()   runs one contiguous segment [lo, hi) of one station, causally:
                Flagit-like plausibility, cross-depth, rain-aware CUSUM, ACI exceedance (hybrid-v2),
                anchored lgbm_delta predictions, ACI repair intervals, LOCF and RF-nolag values.
policies()      turns a segment into repaired/abstained series for every policy compared in the study.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from detectors.crossdepth import crossdepth
from detectors.drift import deviation, mad_scale
from detectors.flagit_like import flagit_like
from detectors.hybrid import AnchoredPredictor, HybridConfig, run_online
from detectors.rules import rules
from features.build import assemble, last_trusted_before, sm5_norm_stats
from intervals.cqr import CQR
from intervals.scale import GMAX, fit_scale, scale_at, wet_mask
from intervals.weighted_cp import COVARIATES
from models import reconstructors as R
from policy import gate as G

SEED = 42


def calibration_rows(model, stations, split="calibrate", reps=2, seed=SEED):
    """Same sampling as intervals.scale.calibration_residuals, but also returns features."""
    rng = np.random.default_rng(seed)
    out = []
    for st in stations:
        tpos = np.repeat(np.flatnonzero((st.split == split) & st.eligible), reps)
        g = R.sample_gaps(rng, len(tpos), gmax=GMAX)
        apos = tpos - g
        ok = apos >= 0
        ok[ok] &= st.trusted0[apos[ok]]
        tpos, apos = tpos[ok], apos[ok]
        med5, iqr5 = sm5_norm_stats(pd.Series(np.where(st.trusted0, st.y, np.nan), index=st.df.index))
        X = assemble(st.F, np.where(st.trusted0, st.y, np.nan), tpos, apos, med5, iqr5)
        yhat = st.y[apos] + model.m.predict(X)
        wet = wet_mask(st.F)[tpos]
        out.append((X, st.y[apos], st.y[tpos], yhat, tpos - apos, wet))
    X = pd.concat([o[0] for o in out], ignore_index=True)
    ya, y, yh, g, w = (np.concatenate([o[i] for o in out]) for i in range(1, 6))
    return X, ya, y, yh, g, w


def hybrid_cfg(h: dict, gamma_int=None, **over) -> HybridConfig:
    inf = lambda v: np.inf if v is None else v
    c = HybridConfig(k=h["k"], h=h["h_dry"], h_wet=inf(h["h_wet"]), m=h["m_dry"], m_wet=inf(h["m_wet"]),
                     gamma=h["gamma"], alpha=h["alpha"], t_reset=h["t_reset"], use_drift=bool(h["use_drift"]),
                     kd=h["kd"] or 1.0, hd=h["hd"] or 20.0,
                     drift_wet_hold=True if h["drift_wet_hold"] is None else h["drift_wet_hold"],
                     gamma_int=gamma_int)
    for k, v in over.items():
        setattr(c, k, v)
    return c


class Context:
    def __init__(self, F: dict, stations: list[R.Station], with_cqr=True, with_learned_detectors=False,
                 lgbm_features_drop: list[str] | None = None):
        self.F = F
        self.dev = stations
        rec = F["reconstructors"]
        self.lgbm = R.LGBMDelta(**rec["lgbm_delta"], name="lgbm_delta")
        X, yd = R.training_rows(stations, "train", np.random.default_rng(SEED))
        self.drop = lgbm_features_drop or []
        if self.drop:        # E8 ablation: neutralize features (constant) so the feature layout is unchanged
            X = X.copy()
            X[self.drop] = 0.0
            self.lgbm.drop = self.drop
        self.lgbm.fit(stations, data=(X, yd))
        self.rf = R.RFNoLag().fit(stations)
        Xc, ya, y, yh, g, w = calibration_rows(self.lgbm, stations)
        res = pd.DataFrame({"g": g, "wet": w, "r": y - yh})
        self.scale = fit_scale(res)
        self.cal_scores = (res.r.abs() / scale_at(self.scale, res.g, res.wet)).to_numpy()
        self.cal_X = Xc[COVARIATES].to_numpy(float)
        if with_cqr:
            self.cqr = CQR(self.lgbm.params, alpha=F["intervals"]["alpha"]).fit(X, yd)
            self.cqr.calibrate(Xc, ya, y)
        cal_dev = [deviation(s.y, s.F["sm10"].to_numpy())[(s.split == "calibrate") & s.eligible] for s in stations]
        self.mad = F["detectors"]["hybrid"].get("drift_mad") or mad_scale(cal_dev)
        self.learned = None
        if with_learned_detectors:
            self._fit_learned()

    def _fit_learned(self):
        from detectors.iforest import IForestDetector, window_features
        from detectors.lstm_ae import LSTMAE, SEQ, seq_features, windows
        st = self.dev
        ifo = IForestDetector().fit([window_features(s.y, s.F["sm10"].to_numpy(), s.F["rain_6h"].to_numpy())[
            (s.split == "train") & s.eligible] for s in st])
        W = []
        for s in st:
            Xs = seq_features(s.y, s.F["sm10"].to_numpy(), s.F["rain_1h"].to_numpy())
            ends = np.flatnonzero((s.split == "train") & s.eligible)[::6]
            W.append(windows(Xs, ends[ends >= SEQ]))
        lae = LSTMAE().fit(np.vstack(W))
        self.learned = {"iforest": ifo, "lstm_ae": lae}


class Segment:
    """One station segment [lo, hi) with corrupted inputs df_obs and corrupted SM5 y_obs."""

    def __init__(self, ctx: Context, wban: str, df_obs: pd.DataFrame, y_obs: np.ndarray, lo: int, hi: int,
                 cfg: HybridConfig | None = None, gamma_int=None, flag_override=None):
        F = ctx.F["detectors"]
        h = F["hybrid"]
        self.ctx, self.lo, self.hi = ctx, lo, hi
        self.st = R.Station(wban, df_obs)
        Fr = self.st.F
        if ctx.drop:
            Fr = Fr.copy()
            for c in ctx.drop:
                if c in Fr.columns:
                    Fr[c] = 0.0
            self.st.F = Fr
        self.y = np.where(np.isfinite(y_obs) & (y_obs >= 0) & (y_obs <= 1), y_obs, np.nan)
        self.y_raw = y_obs
        self.sm10 = df_obs["SOIL_MOISTURE_10"].where(df_obs["elig_sm10"]).to_numpy(float) \
            if "elig_sm10" in df_obs else df_obs["SOIL_MOISTURE_10"].to_numpy(float)
        self.rain6 = df_obs["P_CALC"].rolling(6, min_periods=1).sum().to_numpy()
        self.wet = wet_mask(self.st.F) if not ctx.drop or "rain_6h" not in ctx.drop else \
            np.nan_to_num(self.rain6, nan=0.0) > 0.2
        self.flag = flagit_like(self.y_raw, self.rain6, h["flagit_tau_jump"], h["flagit_plateau_h"]) \
            if flag_override is None else flag_override
        self.rules = rules(self.y_raw)
        self.cross = crossdepth(self.y, self.sm10, self.rain6, h["cross_thr1"], np.inf)
        self.dz = deviation(self.y, self.sm10, self.flag) / ctx.mad
        hist = np.where(self.flag, np.nan, self.y)
        med5, iqr5 = sm5_norm_stats(pd.Series(hist, index=df_obs.index))
        self.med5, self.iqr5 = med5, iqr5
        self.pred = AnchoredPredictor(ctx.lgbm, self.st, self.y, med5, iqr5)
        self.p1 = self.pred.one_step(lo, hi)
        prior = np.flatnonzero(np.isfinite(self.y[:lo]) & ~self.flag[:lo])
        self.a0 = int(prior[-1]) if len(prior) else -1
        self.cfg = cfg or hybrid_cfg(h, gamma_int=gamma_int)
        o = run_online(self.pred, self.p1, lo, hi, ctx.scale, ctx.cal_scores, self.cfg, self.flag, self.cross,
                       self.a0, self.wet, self.dz)
        self.o = o
        self.alarm = o["alarm"]
        self.yhat = np.clip(o["yhat"], 0, 1)
        self.gap = o["gap"]
        self.halfw = o["halfw"]
        pos = np.arange(lo, hi)
        apos = pos - self.gap
        self.locf = np.where(apos >= 0, self.y[np.clip(apos, 0, None)], np.nan)
        self.rf = ctx.rf.m.predict(self.st.F.iloc[lo:hi][R.RF_NOLAG_FEATURES].fillna(-999))

    # ---- values from a given trusted mask (oracle repairs, E3 hidden blocks)
    def anchored(self, trusted: np.ndarray):
        """For every hour in [lo, hi): anchor = last trusted hour before it; lgbm prediction,
        gap and LOCF value from that anchor."""
        pos = np.arange(self.lo, self.hi)
        a = last_trusted_before(trusted, pos)
        out = np.full(len(pos), np.nan)
        ok = a >= 0
        out[ok] = self.pred.batch(pos[ok], a[ok])
        g = np.where(ok, pos - a, GMAX)
        locf = np.where(ok, self.y[np.clip(a, 0, None)], np.nan)
        return np.clip(out, 0, 1), g, locf, a


def policies(seg: Segment, gate: dict, riskaware: dict, fault: np.ndarray | None = None) -> dict:
    """fault: true fault mask over [lo, hi) (for oracle versions). Returns name -> (series, status)."""
    lo, hi = seg.lo, seg.hi
    y = seg.y_raw[lo:hi].astype(float)
    y = np.where(np.isfinite(y) & (y >= 0) & (y <= 1), y, np.nan)
    al = seg.alarm
    rules_al = seg.rules[lo:hi]
    out = {
        "none": G.none(al, y),
        "always_locf": G.always(al, y, seg.locf),
        "always_rf": G.always(al, y, seg.rf),
        "always_lgbm": G.always(al, y, seg.yhat),
        "risk_aware": G.risk_aware(rules_al, y, seg.rf, _locf_from(seg, rules_al), riskaware["tau_r"]),
        "gated_lgbm_aci": G.gated(al, y, seg.yhat, seg.halfw, seg.locf, gate["tau_w"], gate["tau_d"]),
    }
    if fault is not None:
        trusted = np.isfinite(seg.y) & ~seg.flag
        trusted[lo:hi] &= ~fault
        yh, g, locf, _ = seg.anchored(trusted)
        hw = seg.o["q_int"] * scale_at(seg.ctx.scale, g, seg.wet[lo:hi])
        out["oracle_locf"] = G.always(fault, y, locf)
        out["oracle_rf"] = G.always(fault, y, seg.rf)
        out["oracle_lgbm"] = G.always(fault, y, yh)
        out["oracle_gated"] = G.gated(fault, y, yh, hw, locf, gate["tau_w"], gate["tau_d"])
    return out


def _locf_from(seg: Segment, alarm: np.ndarray) -> np.ndarray:
    trusted = np.isfinite(seg.y).copy()
    trusted[seg.lo:seg.hi] &= ~alarm
    pos = np.arange(seg.lo, seg.hi)
    a = last_trusted_before(trusted, pos)
    return np.where(a >= 0, seg.y[np.clip(a, 0, None)], np.nan)


def detector_alarms(seg: Segment, names=("rules", "flagit_like", "crossdepth", "iforest", "lstm_ae", "cusum",
                                         "hybrid_v1", "hybrid_v2")) -> dict:
    ctx, lo, hi = seg.ctx, seg.lo, seg.hi
    D = ctx.F["detectors"]
    out = {}
    for n in names:
        if n == "rules":
            out[n] = seg.rules[lo:hi]
        elif n == "flagit_like":
            out[n] = seg.flag[lo:hi]
        elif n == "crossdepth":
            c = D["crossdepth"]
            out[n] = crossdepth(seg.y, seg.sm10, seg.rain6, c["thr1"], c["thr6"] if c["thr6"] is not None else np.inf)[lo:hi]
        elif n in ("iforest", "lstm_ae"):
            if ctx.learned is None:
                ctx._fit_learned()
            out[n] = _learned(seg, n)
        elif n == "cusum":
            c = D["cusum"]
            cfg = HybridConfig(use_rules=False, use_cross=False, use_aci=False, k=c["k"], h=c["h"], t_reset=c["t_reset"])
            out[n] = run_online(seg.pred, seg.p1, lo, hi, ctx.scale, ctx.cal_scores, cfg, seg.rules, seg.cross,
                                seg.a0, seg.wet)["alarm"]
        elif n == "hybrid_v1":
            c = D["hybrid_v1_failed"]
            cfg = HybridConfig(k=c["k"], h=c["h"], m=c["m"], gamma=c["gamma"], alpha=c["alpha"], t_reset=c["t_reset"])
            cross = crossdepth(seg.y, seg.sm10, seg.rain6, c["thr1"], np.inf)
            out[n] = run_online(seg.pred, seg.p1, lo, hi, ctx.scale, ctx.cal_scores, cfg, seg.rules, cross,
                                seg.a0, seg.wet)["alarm"]
        elif n == "hybrid_v2":
            out[n] = seg.alarm
    return out


def _learned(seg, n):
    from detectors.iforest import IForestDetector, window_features
    from detectors.lstm_ae import LSTMAE, SEQ, seq_features, windows
    lo, hi = seg.lo, seg.hi
    d = seg.ctx.learned[n]
    q = seg.ctx.F["detectors"][n]["q"]
    if n == "iforest":
        sc = d.score(window_features(seg.y_raw, seg.sm10, seg.rain6))
        return IForestDetector.alarms(seg.y_raw, sc, d.threshold(q))[lo:hi]
    X = seq_features(seg.y_raw, seg.sm10, seg.st.F["rain_1h"].to_numpy())
    ends = np.arange(max(lo, SEQ), hi)
    sc = np.zeros(len(seg.y_raw))
    sc[ends] = d.score(windows(X, ends))
    return LSTMAE.alarms(seg.y_raw, sc, d.threshold(q))[lo:hi]


def detection_metrics(alarm: np.ndarray, label: np.ndarray, scored: np.ndarray, types: tuple, recs=None,
                      lo: int = 0) -> dict:
    """Pooled detection counts for one segment (sum across segments, then finalize())."""
    c = {"fp": int((alarm & scored & (label == 0)).sum()), "clean": int((scored & (label == 0)).sum())}
    for k, t in enumerate(types, 1):
        sel = scored & (label == k)
        c[f"tp_{t}"] = int((alarm & sel).sum())
        c[f"fn_{t}"] = int((~alarm & sel).sum())
        c[f"win_{t}"] = 0
        c[f"det_{t}"] = 0
        c[f"delay_{t}"] = []
    for r in recs or []:
        s, L, t = r["start"] - lo, r["length"], r["type"]
        if s < 0 or s + L > len(alarm) or not (label[s:s + L] > 0).any():
            continue
        c[f"win_{t}"] += 1
        hit = np.flatnonzero(alarm[s:s + L] & (label[s:s + L] > 0))
        if len(hit):
            c[f"det_{t}"] += 1
            c[f"delay_{t}"].append(int(hit[0]))
    return c


def finalize(counts: list[dict], types: tuple) -> dict:
    tot = {}
    for c in counts:
        for k, v in c.items():
            tot[k] = tot.get(k, [] if isinstance(v, list) else 0) + v
    fp, clean = tot["fp"], tot["clean"]
    out = {"far": fp / max(clean, 1), "fp": fp, "clean_hours": clean}
    TP = FN = 0
    f1s = []
    for t in types:
        tp, fn = tot[f"tp_{t}"], tot[f"fn_{t}"]
        TP, FN = TP + tp, FN + fn
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        f1s.append(f1)
        out.update({f"f1_{t}": f1, f"precision_{t}": tp / max(tp + fp, 1), f"recall_{t}": tp / max(tp + fn, 1),
                    f"windows_detected_{t}": tot[f"det_{t}"] / max(tot[f"win_{t}"], 1),
                    f"delay_median_{t}": float(np.median(tot[f"delay_{t}"])) if tot[f"delay_{t}"] else np.nan,
                    f"n_windows_{t}": tot[f"win_{t}"]})
    out.update({"precision": TP / max(TP + fp, 1), "recall": TP / max(TP + FN, 1),
                "f1": 2 * TP / max(2 * TP + fp + FN, 1), "macro_f1": float(np.mean(f1s))})
    return out
