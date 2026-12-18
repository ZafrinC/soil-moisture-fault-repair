"""Single-column paper figures (B9 v3):
  figs/e1_station_map_col.{pdf,png}  3.5 x 2.2 in station map
  figs/e9_irrigation_col.{pdf,png}   3.5 x 1.6 in irrigation decision errors (trigger + FAO-56)

Redrawn from saved results only (no rerun). Run: python -m figs.paper_col
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from experiments.common import ROOT


def station_map():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from experiments.e1_stations import state_polygons
    from figs.style import REGION_COLORS, SINGLE, apply, savefig
    apply()
    sel = pd.read_csv(ROOT / "results/e1/latest/stations.csv", dtype={"wban": str})
    fig = plt.figure(figsize=(SINGLE, 2.2))
    ax = fig.add_axes([0.0, 0.0, 0.73, 1.0])
    k = math.cos(math.radians(38))
    for poly in state_polygons():
        ax.plot(poly[:, 0] * k, poly[:, 1], color="#c4c4c4", lw=0.3, zorder=1)
    for reg, col in REGION_COLORS.items():
        for role, mk, sz in (("heldout", "o", 16), ("dev", "*", 75)):
            s = sel[(sel.region == reg) & (sel.role == role)]
            if len(s):
                ax.scatter(s.lon * k, s.lat, s=sz, c=col, marker=mk, edgecolors="black", linewidths=0.4, zorder=3)
    ax.set_aspect("equal")
    ax.set_xlim(-125.0 * k, -66.5 * k)
    ax.set_ylim(24.3, 49.6)
    ax.axis("off")
    h = [Line2D([], [], ls="", marker="s", ms=4.5, mfc=c, mec="none", label=r) for r, c in REGION_COLORS.items()]
    h += [Line2D([], [], ls="", marker="*", ms=7, mfc="white", mec="black", mew=0.5, label="Development (5)"),
          Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec="black", mew=0.5, label="Held-out (20)")]
    fig.legend(handles=h, loc="center left", bbox_to_anchor=(0.72, 0.5), fontsize=6, frameon=False,
               handletextpad=0.3, labelspacing=0.45, borderaxespad=0.0)
    savefig(fig, "e1_station_map_col")


def irrigation():
    import matplotlib.pyplot as plt
    from experiments.e7_compare import NICE
    from figs.style import COLORS, SINGLE, apply, savefig
    apply()
    d = ROOT / "results/e9_irrigation/latest"
    tg, bk = pd.read_csv(d / "trigger.csv"), pd.read_csv(d / "bucket.csv")
    tg, bk = tg[tg.role == "heldout"].set_index("policy"), bk[bk.role == "heldout"].set_index("policy")
    pols = ["none", "always_locf", "always_rf", "risk_aware", "always_lgbm", "gated_lgbm_aci",
            "oracle_lgbm", "oracle_gated"]
    y = np.arange(len(pols))[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(SINGLE, 1.6), sharey=True)
    for ax, df, f, m, xl in ((axs[0], tg, "false_events", "missed_events", "Threshold-trigger events"),
                             (axs[1], bk, "false_irrigation_days", "missed_irrigation_days", "FAO-56 decision days")):
        ax.barh(y + 0.2, df.loc[pols, f], 0.4, color=COLORS["rules"], label="false")
        ax.barh(y - 0.2, df.loc[pols, m], 0.4, color=COLORS["hybrid"], label="missed")
        ax.set_xlabel(xl, fontsize=7)
        ax.tick_params(axis="x", labelsize=6)
        ax.axhline(1.5, color="0.6", lw=0.5, ls=":")   # oracle policies below the line
    axs[0].xaxis.set_major_locator(plt.MaxNLocator(3))
    axs[1].xaxis.set_major_locator(plt.MaxNLocator(3))
    lab = {**NICE, "gated_lgbm_aci": "Gated (frozen)"}   # Fig. 5 label only
    axs[0].set_yticks(y, [lab[p] for p in pols], fontsize=6)
    axs[0].legend(fontsize=6, frameon=False, loc="lower right", handlelength=1.0)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    savefig(fig, "e9_irrigation_col")


if __name__ == "__main__":
    station_map()
    irrigation()
