"""Chronological splits, identical at every station.

Times are LST hour-beginning (see data/clean.py). Split boundaries are whole
calendar days, inclusive on both ends.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _cfg() -> dict:
    return yaml.safe_load((ROOT / "config/base.yaml").read_text())["splits"]


def _span(a: str, b: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[first hour of day a, first hour of day after b)."""
    return pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1)


def test_windows(cfg: dict | None = None) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    cfg = cfg or _cfg()
    return [_span(a, b) for a, b in cfg["test_windows"]]


def assign_split(index: pd.DatetimeIndex, cfg: dict | None = None) -> pd.Series:
    """Label each hour: train / tune / calibrate / test / '' (outside all)."""
    cfg = cfg or _cfg()
    lab = np.full(len(index), "", dtype=object)
    for name in ("train", "tune", "calibrate"):
        lo, hi = _span(*cfg[name])
        lab[(index >= lo) & (index < hi)] = name
    for lo, hi in test_windows(cfg):
        lab[(index >= lo) & (index < hi)] = "test"
    return pd.Series(lab, index=index, name="split")


def window_id(index: pd.DatetimeIndex, cfg: dict | None = None) -> pd.Series:
    """Test window number 1..9, 0 outside the test period."""
    cfg = cfg or _cfg()
    w = np.zeros(len(index), dtype=np.int8)
    for k, (lo, hi) in enumerate(test_windows(cfg), 1):
        w[(index >= lo) & (index < hi)] = k
    return pd.Series(w, index=index, name="window")


def scored_mask(index: pd.DatetimeIndex, cfg: dict | None = None) -> pd.Series:
    """True for test hours after the warm-up (first `warmup_hours` of each window)."""
    cfg = cfg or _cfg()
    m = np.zeros(len(index), dtype=bool)
    warm = pd.Timedelta(hours=cfg["warmup_hours"])
    for lo, hi in test_windows(cfg):
        m[(index >= lo + warm) & (index < hi)] = True
    return pd.Series(m, index=index, name="scored")
