"""One figure style for the whole paper.

Usage:
    from figs.style import apply, savefig, COLORS, SINGLE, FULL
    apply()
    fig, ax = plt.subplots(figsize=(FULL, 2.4))
    ...
    savefig(fig, "e3_coverage")   # -> figs/e3_coverage.pdf + .png (300 dpi)

No titles inside plots: captions carry them.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent
SINGLE = 3.5    # in, IEEE single column
FULL = 7.16     # in, IEEE full width

# Okabe-Ito colorblind-safe palette
OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#999999",
}

# Method -> color, fixed for every figure. Proposed methods use vermillion,
# the conventional baselines use blue, and other baselines use the remaining hues.
# Methods that never appear in the same panel may share a hue.
COLORS = {
    # reconstructors
    "lgbm_delta": OI["vermillion"],
    "lgbm_edge": OI["orange"],
    "rf_nolag": OI["blue"],
    "locf": OI["grey"],
    "mean": OI["black"],
    "linear_interp": OI["skyblue"],
    "kalman": OI["green"],
    "knn": OI["yellow"],
    "saits": OI["purple"],
    "brits": "#882255",
    # detectors
    "hybrid": OI["vermillion"],
    "rules": OI["blue"],
    "cusum": OI["green"],
    "crossdepth": OI["skyblue"],
    "iforest": OI["yellow"],
    "lstm_ae": OI["purple"],
    "flagit_like": OI["grey"],
    # intervals
    "aci": OI["vermillion"],
    "split_cp": OI["blue"],
    "cqr": OI["green"],
    "weighted_cp": OI["purple"],
    "local_recal_3": "#9ecae1",
    "local_recal_7": OI["skyblue"],
    "local_recal_14": "#08519c",
    # policies
    "gated_lgbm_aci": OI["vermillion"],
    "no_repair": OI["black"],
    "always_locf": OI["grey"],
    "always_rf": OI["blue"],
    "always_lgbm": OI["orange"],
    "risk_aware": OI["skyblue"],
    "oracle": OI["green"],
    # station roles / regions
    "dev": OI["vermillion"],
    "heldout": OI["blue"],
    "candidate": "#c8c8c8",
}

REGION_COLORS = {
    "Southeast humid": OI["green"],
    "Great Plains": OI["orange"],
    "Southwest arid": OI["vermillion"],
    "Mountain West": OI["purple"],
    "Midwest": OI["blue"],
    "Northeast": OI["skyblue"],
    "Pacific": OI["black"],
}

LABELS = {
    "lgbm_delta": "Anchored LightGBM (proposed)",
    "rf_nolag": "RF without lags (conventional)",
    "hybrid": "Hybrid (proposed)",
    "rules": "Rules (conventional)",
    "aci": "ACI (proposed)",
    "split_cp": "Split CP (conventional)",
    "gated_lgbm_aci": "Gated (proposed)",
}


def apply() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=[OI[k] for k in
                                             ["blue", "vermillion", "green", "orange",
                                              "purple", "skyblue", "yellow", "black"]]),
        "savefig.dpi": 300,
        "pdf.fonttype": 42,   # embed TrueType: IEEE PDF eXpress friendly
        "ps.fonttype": 42,
    })


def savefig(fig, name: str, out_dir: Path | None = None) -> list[Path]:
    """Save <name>.pdf and <name>.png (300 dpi); bbox tight so nothing is clipped."""
    d = Path(out_dir) if out_dir else FIG_DIR
    d.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = d / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.02, dpi=300)
        paths.append(p)
    plt.close(fig)
    return paths
