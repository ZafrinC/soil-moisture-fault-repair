"""Irrigation decision metrics (E9): a policy's series vs the clean truth."""
from __future__ import annotations

import numpy as np
import pandas as pd

from irrigation.trigger import DOSE_MM, events

MATCH_H = 6


def trigger_metrics(truth: np.ndarray, series: np.ndarray, thr: float, index: pd.DatetimeIndex,
                    scored: np.ndarray) -> dict:
    et, es = events(np.where(scored, truth, np.nan), thr), events(np.where(scored, series, np.nan), thr)
    matched_s = np.array([np.any(np.abs(et - e) <= MATCH_H) for e in es], bool) if len(es) else np.array([], bool)
    matched_t = np.array([np.any(np.abs(es - e) <= MATCH_H) for e in et], bool) if len(et) else np.array([], bool)
    days = pd.DatetimeIndex(index[scored]).normalize().unique()
    dt = set(pd.DatetimeIndex(index[et]).normalize()) if len(et) else set()
    ds = set(pd.DatetimeIndex(index[es]).normalize()) if len(es) else set()
    acc = float(np.mean([(d in dt) == (d in ds) for d in days])) if len(days) else np.nan
    # stress: truth below threshold, and the policy has not irrigated in the previous 24 h
    irrigated = np.zeros(len(truth), bool)
    for e in es:
        irrigated[e:e + 24] = True
    stress = int((scored & np.isfinite(truth) & (truth < thr) & ~irrigated).sum())
    stress_truth = 0
    irr_t = np.zeros(len(truth), bool)
    for e in et:
        irr_t[e:e + 24] = True
    stress_truth = int((scored & np.isfinite(truth) & (truth < thr) & ~irr_t).sum())
    return {"events_truth": len(et), "events_policy": len(es), "false_events": int((~matched_s).sum()),
            "missed_events": int((~matched_t).sum()), "decision_accuracy": acc,
            "water_over_mm": float(DOSE_MM * (~matched_s).sum()), "stress_hours": stress,
            "stress_hours_truth": stress_truth}


def bucket_metrics(sched_truth: pd.DataFrame, sched_policy: pd.DataFrame) -> dict:
    j = sched_truth.join(sched_policy, lsuffix="_t", rsuffix="_p", how="inner")
    return {"days": len(j), "false_irrigation_days": int((j.irrigate_p & ~j.irrigate_t).sum()),
            "missed_irrigation_days": int((~j.irrigate_p & j.irrigate_t).sum()),
            "decision_accuracy": float((j.irrigate_p == j.irrigate_t).mean()) if len(j) else np.nan,
            "water_over_mm": float(np.clip(j.amount_mm_p - j.amount_mm_t, 0, None).sum()),
            "water_under_mm": float(np.clip(j.amount_mm_t - j.amount_mm_p, 0, None).sum())}
