"""Framework block diagram (single column) -> figs/framework.pdf/.png.

Run: python -m figs.framework
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from figs.style import OI, SINGLE, apply, savefig

PROPOSED = "#FBE3D1"   # light vermillion tint for the proposed stages
NEUTRAL = "#EEEEEE"


def box(ax, x, y, w, h, title, sub=None, fc=NEUTRAL, ec="k"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.02",
                                fc=fc, ec=ec, lw=0.7))
    if sub:
        ax.text(x, y + h * 0.17, title, ha="center", va="center", fontsize=7.5, weight="bold")
        ax.text(x, y - h * 0.2, sub, ha="center", va="center", fontsize=6.3)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=7.5, weight="bold")


def arrow(ax, p, q, label=None, lpos=0.5, dx=0.012, dy=0.0, ls="-", ha="left"):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k", ls=ls,
                                                     shrinkA=0, shrinkB=0, mutation_scale=7))
    if label:
        x = p[0] + (q[0] - p[0]) * lpos + dx
        y = p[1] + (q[1] - p[1]) * lpos + dy
        ax.text(x, y, label, fontsize=6.3, ha=ha, va="center", style="italic")


def main():
    apply()
    fig = plt.figure(figsize=(SINGLE, 3.35))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # rows
    box(ax, 0.5, 0.925, 0.92, 0.10, "Sensor inputs (hour $t$)",
        "SM5 $y_t$, SM10, rain, air temp., RH, solar, soil temp.")
    box(ax, 0.53, 0.745, 0.86, 0.11, "Anchored reconstructor",
        r"$\hat{y}_t = a_t + f(\mathbf{x}_t)$  (LightGBM on change from anchor)", fc=PROPOSED)
    box(ax, 0.31, 0.545, 0.44, 0.13, "Hybrid detector",
        "rules | cross-depth |\nCUSUM | ACI exceedance", fc=PROPOSED)
    box(ax, 0.79, 0.545, 0.38, 0.13, "ACI interval",
        r"$\hat{y}_t \pm q_t\,s(g_t,w_t)$" + "\n" + r"$\alpha_t$ updated on non-alarmed hours", fc=PROPOSED)
    box(ax, 0.15, 0.315, 0.22, 0.09, "Keep $y_t$", "trusted reading")
    box(ax, 0.64, 0.315, 0.62, 0.10, "Repair-or-abstain gate",
        r"$u_t \leq \tau_w$ and $|\hat{y}_t - a_t| \leq \tau_d$ ?", fc=PROPOSED)
    box(ax, 0.47, 0.085, 0.34, 0.09, "Repaired", r"value $\hat{y}_t$", fc="#D5EFE6")
    box(ax, 0.83, 0.085, 0.30, 0.09, "Unresolved", "human review", fc="#E4E4E4")

    # flow
    arrow(ax, (0.53, 0.875), (0.53, 0.80))
    arrow(ax, (0.30, 0.69), (0.30, 0.61), r"$\hat{y}_t$, $y_t$", dx=0.015)
    arrow(ax, (0.79, 0.69), (0.79, 0.61), r"$\hat{y}_t$", dx=0.015)
    arrow(ax, (0.60, 0.545), (0.53, 0.545))
    arrow(ax, (0.15, 0.48), (0.15, 0.36), "no alarm", dx=0.015)
    arrow(ax, (0.45, 0.48), (0.45, 0.365), "alarm", dx=0.015)
    arrow(ax, (0.79, 0.48), (0.79, 0.365), r"half-width $u_t$", dx=0.015)
    arrow(ax, (0.50, 0.265), (0.47, 0.13), "yes", dx=-0.015, ha="right")
    arrow(ax, (0.80, 0.265), (0.83, 0.13), "no", dx=0.015)
    # trusted-anchor feedback (dashed), from Keep back to the reconstructor
    ax.plot([0.04, 0.018, 0.018, 0.07], [0.315, 0.315, 0.745, 0.745], color="k", lw=0.7, ls="--")
    ax.annotate("", xy=(0.10, 0.745), xytext=(0.06, 0.745),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k", shrinkA=0, shrinkB=0, mutation_scale=7))
    ax.text(0.042, 0.53, "trusted anchor $a_t$", rotation=90, fontsize=6.3, ha="center", va="center",
            style="italic")
    savefig(fig, "framework")


if __name__ == "__main__":
    main()
