"""B13 1.7: redraw three paper figures from their saved CSVs at the final printed size (vector PDF + PNG 300 dpi),
with every label, tick and legend >= 8 pt. Data are read from results/*/latest; nothing is recomputed.

Usage: python -m figs.b13_redraw
  figs/e3b_anatomy_2x2     <- results/b11_variants_original/latest/intervals_by_station.csv   5.73 x 1.75 in
  figs/e3d_kingston_case   <- results/e3d_kingston_case/latest/{hourly,events}.csv           5.73 x 1.6 in
  figs/b11_risk_coverage   <- results/b11_analyze/latest/a2_gate_{variants,matched}.csv       6.44 x 1.75 in
Each figure is saved at exactly its figsize (no bbox cropping), so \\includegraphics[width=0.9\\textwidth]
(= 6.44 in) prints it at 100%. The script then checks every Text artist has fontsize >= 8 and reads the font
sizes back from the PDF content streams.
"""
from __future__ import annotations

import re
import shutil
import zlib

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common import ROOT
from figs.style import FIG_DIR, OI, apply

W = 6.44            # 0.9\textwidth (risk-coverage figure)
W85 = round(0.80 * 7.16, 2)   # 5.73 in = 0.8\textwidth (anatomy and Kingston figures, page-limit cuts)
FS = 8
UNIT = "m\u00b3 m\u207b\u00b3"   # Unicode superscripts at full 8 pt (mathtext would shrink them to 5.6 pt)
RAINU = "mm h\u207b\u00b9"
ARCHIVE = FIG_DIR / "_superseded_b12"


def save(fig, name):
    texts = [t for t in fig.findobj(plt.Text) if t.get_text().strip() and t.get_visible()]
    small = [(t.get_text(), t.get_fontsize()) for t in texts if t.get_fontsize() < FS - 1e-9]
    assert not small, (name, small)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=300)
    size = fig.get_size_inches()
    plt.close(fig)
    return size, min(t.get_fontsize() for t in texts)


def pdf_font_sizes(path):
    raw = path.read_bytes()
    sizes = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        try:
            s = zlib.decompress(m.group(1))
        except zlib.error:
            continue
        sizes += [float(x) for x in re.findall(rb"/F\d+\s+([\d.]+)\s+Tf", s)]
    w, h = [float(v) for v in re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)", raw).groups()]
    return min(sizes) if sizes else None, w / 72, h / 72


def anatomy():
    from experiments.b11_variants_score import STEPS
    IS = pd.read_csv(ROOT / "results/b11_variants_original/latest/intervals_by_station.csv", dtype={"wban": str})
    short = {"conventional": "Conv.", "rf_abs": "RF abs", "rf_delta": "RF Δ", "lgbm_abs": "LGBM abs",
             "lgbm_delta": "LGBM Δ", "+normalized": "+norm", "+ACI": "+ACI", "+weighted CP": "+WCP"}
    alpha = 0.10
    fig, ax = plt.subplots(2, 1, figsize=(W85, 1.75), sharex=True, layout="constrained",
                           gridspec_kw={"height_ratios": [1.5, 1.0]})
    fig.get_layout_engine().set(h_pad=0.02, w_pad=0.02, hspace=0.02)
    rng = np.random.default_rng(0)
    for i, (step, v, meth) in enumerate(STEPS):
        S = IS[(IS.variant == v) & (IS.interval == meth)]
        for a, col in ((ax[0], "coverage"), (ax[1], "mean_width")):
            h = S[S.role == "heldout"][col].to_numpy()
            d = S[S.role == "dev"][col].to_numpy()
            a.boxplot(h, positions=[i], widths=0.45, showfliers=False, medianprops={"color": OI["vermillion"]},
                      boxprops={"color": "0.3"}, whiskerprops={"color": "0.3"}, capprops={"color": "0.3"})
            a.plot(i + rng.uniform(-0.12, 0.12, len(h)), h, "o", ms=2.2, color=OI["blue"], alpha=0.8,
                   label="held-out station" if i == 0 else None)
            a.plot(np.full(len(d), i + 0.32), d, "x", ms=3, color=OI["grey"],
                   label="development station" if i == 0 else None)
    ax[0].axhline(1 - alpha, color="k", lw=0.6, ls="--")
    ax[0].set_ylabel("Coverage", fontsize=FS)
    ax[0].set_ylim(0, 1.02)
    for a in ax:
        a.axvline(4.5, color="0.6", lw=0.5, ls=":")
        a.tick_params(which="both", labelsize=FS)
    ax[0].legend(loc="lower right", fontsize=FS, frameon=False, handletextpad=0.3, borderaxespad=0.2)
    ax[1].set_yscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    from matplotlib.ticker import FixedLocator
    ax[1].yaxis.set_major_locator(FixedLocator([0.003, 0.01, 0.03, 0.1, 0.3]))
    ax[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))   # plain decimals, no exponents
    ax[1].yaxis.set_minor_formatter(NullFormatter())
    ax[1].set_ylabel(f"Width ({UNIT})", fontsize=FS)
    ax[1].set_xticks(range(len(STEPS)), [short[s] for s, _, _ in STEPS], fontsize=FS)
    ax[0].text(2.0, 0.05, "raw split CP, identical features and anchors", ha="center", fontsize=FS, style="italic")
    fig.align_ylabels(ax)
    return save(fig, "e3b_anatomy_2x2")


def kingston():
    from experiments.e3d_kingston_case import COMP
    from policy.gate import ABSTAIN, REPAIR
    d = ROOT / "results/e3d_kingston_case/latest"
    H = pd.read_csv(d / "hourly.csv", parse_dates=["time"])
    E = pd.read_csv(d / "events.csv", parse_dates=["time"])
    t = pd.to_datetime(H.time)
    fig, ax = plt.subplots(3, 1, figsize=(W85, 1.6), sharex=True, layout="constrained",
                           gridspec_kw={"height_ratios": [1.25, 0.5, 1.8]})
    fig.get_layout_engine().set(h_pad=0.01, w_pad=0.01, hspace=0.0)
    a = ax[0]
    ab = (H.status == ABSTAIN).to_numpy()
    a.fill_between(t, 0, 1, where=ab, transform=a.get_xaxis_transform(), color=OI["grey"], alpha=0.25, lw=0,
                   step="mid", label="unresolved")
    a.plot(t, H.sm10, color=OI["blue"], lw=0.7, label="SM10")
    a.plot(t, H.sm5, color=OI["vermillion"], lw=0.7, label="SM5")
    rep = H.status == REPAIR
    a.plot(t[rep], H.gated_out[rep], ".", ms=1.8, color=OI["green"], label="repaired")
    for kind, mk in (("sm5_jump", "v"), ("two_depth", "D")):
        e = E[E.kind == kind]
        if len(e):
            yv = H.set_index("time").sm5.reindex(e.time)
            a.plot(e.time, yv + 0.012, mk, ms=2.5, mfc="none", mec="k", mew=0.6,
                   label="SM5 jump, no rain" if kind == "sm5_jump" else "two-depth spike")
    a.set_ylabel(f"SM ({UNIT})", fontsize=FS)
    fig.legend(*a.get_legend_handles_labels(), fontsize=FS, ncol=6, loc="outside upper center", frameon=False,
               handlelength=1.2, columnspacing=1.0, handletextpad=0.4, borderpad=0.0, markerscale=1.5)
    ax[1].bar(t, H.rain, width=1 / 24, color=OI["skyblue"])
    ax[1].text(0.30, 0.95, f"rain ({RAINU})", transform=ax[1].transAxes, ha="left", va="top", fontsize=FS)   # in-panel label (1.6 in height)
    r = ax[2]
    shown = [c for c in COMP if c != "drift"] + ["alarm"]      # drift is disabled in the frozen config
    labels = {"rules": "rules", "cusum": "CUSUM", "cross": "cross-depth", "aci": "ACI exceed.", "alarm": "any alarm"}
    for j, c in enumerate(shown):
        m = H[f"c_{c}" if c != "alarm" else "alarm"].to_numpy(bool)
        r.plot(t[m], np.full(m.sum(), j), "|", ms=3, color="k" if c == "alarm" else OI["orange"])
    r.set_yticks(range(len(shown)), [labels[c] for c in shown])
    r.set_ylim(-0.6, len(shown) - 0.4)
    r.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
    r.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    for x in ax:
        x.tick_params(labelsize=FS)
    ax[1].yaxis.set_major_locator(plt.MaxNLocator(2))
    fig.align_ylabels(ax)
    return save(fig, "e3d_kingston_case")


def overlaps(fig):
    """Display-space check: every visible text box and legend box vs every data curve path and marker extent.
    Returns a list of (text, artist) collisions (empty = clean)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = []
    for a in fig.axes:
        for t in a.texts:
            boxes.append((t.get_text().replace("\n", " / "), t.get_window_extent(r)))
        lg = a.get_legend()
        if lg:
            boxes.append(("legend", lg.get_window_extent(r)))
    for lg in fig.legends:
        boxes.append(("legend", lg.get_window_extent(r)))
    hits = []
    for a in fig.axes:
        for ln in a.get_lines():
            xy = ln.get_xydata()
            path = ln.get_transform().transform_path(ln.get_path())
            has_line = ln.get_linestyle() not in ("None", "", " ") and len(xy) > 1
            ext = ln.get_window_extent(r) if ln.get_marker() not in (None, "None", "", " ") else None
            for name, bb in boxes:
                if has_line and path.intersects_bbox(bb, filled=False):
                    hits.append((name, f"curve {ln.get_label()}"))
                if ext is not None and ext.overlaps(bb):
                    hits.append((name, f"marker {ln.get_label()}"))
    for i in range(len(boxes)):                       # text vs text (including legend boxes)
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                hits.append((boxes[i][0], f"text {boxes[j][0]}"))
    for a in fig.axes:                                 # an in-axes legend must stay inside its panel
        lg = a.get_legend()
        if lg:
            lb, ab = lg.get_window_extent(r), a.get_window_extent(r)
            if lb.x0 < ab.x0 - 0.5 or lb.x1 > ab.x1 + 0.5 or lb.y0 < ab.y0 - 0.5 or lb.y1 > ab.y1 + 0.5:
                hits.append(("legend", "outside its panel"))
    return hits


def risk_coverage():
    d = ROOT / "results/b11_analyze/latest"
    V = pd.read_csv(d / "a2_gate_variants.csv")
    M = pd.read_csv(d / "a2_gate_matched.csv")
    keys = [k for k in ("heldout", "fresh_v3") if k in set(V["set"])]
    col = {"uncertainty-only (tau_w)": OI["blue"], "agreement-only (tau_d)": OI["orange"],
           "combined c x (0.02, 0.01)": OI["vermillion"]}
    lab = {"uncertainty-only (tau_w)": "width only",          # words, not tau subscripts (mathtext = 5.6 pt)
           "agreement-only (tau_d)": "agreement with LOCF only",
           "combined c x (0.02, 0.01)": "combined (width and agreement)"}
    panel = {"heldout": "held-out (hybrid-v2)", "fresh_v3": "fresh (hybrid-v3)"}

    def draw(layout):
        fig, ax = plt.subplots(1, len(keys), figsize=(W, 1.75), sharey=True, layout="constrained")
        ax = np.atleast_1d(ax)
        for a, k in zip(ax, keys):
            for v in col:
                c = V[(V["set"] == k) & (V.variant == v)].sort_values("unresolved_fault")
                a.plot(100 * c.unresolved_fault, c.rmse_fault, color=col[v], lw=1.0, label=lab[v])
                a.plot(100 * c.unresolved_fault, c.rmse_fault_locf_filled, color=col[v], lw=0.8, ls="--",
                       label="_dashed")
            fr = M[(M["set"] == k) & M.variant.str.startswith("FROZEN")].iloc[0]
            a.plot(100 * fr.unresolved_fault, fr.rmse_fault, "k*", ms=7, label="frozen operating point")
            a.plot(100 * fr.unresolved_fault, fr.rmse_fault_locf_filled, "k*", ms=7, mfc="none", label="_frozen_filled")
            a.set_xlabel("Unresolved fault hours (%)", fontsize=FS)
            a.set_xlim(0, 40)
            a.set_ylim(0.0370, 0.0585)
            a.set_yticks([0.040, 0.045, 0.050, 0.055], ["0.040", "0.045", "0.050", "0.055"])
            a.tick_params(labelsize=FS)
            if layout == "inside":
                a.text(0.98, 0.03, panel[k], transform=a.transAxes, fontsize=FS, ha="right", va="bottom")
            else:
                a.set_title(panel[k], fontsize=FS, pad=2)
        ax[0].set_ylabel(f"Fault-hour RMSE ({UNIT})", fontsize=FS)
        h, l = ax[-1].get_legend_handles_labels()
        if layout == "inside":
            ax[-1].legend(h, l, fontsize=FS, loc="upper center", ncol=2, frameon=False, handlelength=1.5,
                          columnspacing=0.8, handletextpad=0.4, borderaxespad=0.15, labelspacing=0.2)
        else:
            fig.legend(h, l, fontsize=FS, loc="outside upper center", ncol=4, frameon=False, handlelength=1.5,
                       columnspacing=1.0, handletextpad=0.4, borderpad=0.0)
        ax[0].text(0.02, 0.03, "solid: unresolved excluded\ndashed: filled with last trusted value",
                   transform=ax[0].transAxes, fontsize=FS, style="italic")
        return fig

    for layout in ("inside", "above"):
        fig = draw(layout)
        hits = overlaps(fig)
        # the legend must also stay inside the figure (no clipping)
        r = fig.canvas.get_renderer()
        fb = fig.bbox
        lgs = [a.get_legend() for a in fig.axes if a.get_legend()] + list(fig.legends)
        clipped = [lg for lg in lgs if lg.get_window_extent(r).x0 < fb.x0 - 0.5 or lg.get_window_extent(r).x1 > fb.x1 + 0.5]
        print(f"risk_coverage layout '{layout}': {len(hits)} text/curve overlaps, {len(clipped)} clipped legends",
              hits[:6])
        if not hits and not clipped:
            break
        plt.close(fig)
    else:
        raise SystemExit("no overlap-free layout found")
    RC_CHECK.update({"layout": layout, "overlaps": len(hits)})
    return save(fig, "b11_risk_coverage")


RC_CHECK = {}


def main():
    apply()
    ARCHIVE.mkdir(exist_ok=True)
    names = ["e3b_anatomy_2x2", "e3d_kingston_case", "b11_risk_coverage"]
    for n in names:
        for ext in ("pdf", "png"):
            src = FIG_DIR / f"{n}.{ext}"
            if src.exists() and not (ARCHIVE / src.name).exists():
                shutil.copy2(src, ARCHIVE / src.name)
    rows = []
    for n, f in zip(names, (anatomy, kingston, risk_coverage)):
        size, mpl_min = f()
        pdf_min, wi, hi = pdf_font_sizes(FIG_DIR / f"{n}.pdf")
        rows.append({"figure": n, **({"layout": RC_CHECK.get("layout"), "text_curve_overlaps": RC_CHECK.get("overlaps")} if n == "b11_risk_coverage" else {}), "width_in": round(wi, 3), "height_in": round(hi, 3), "min_font_pt_artists": mpl_min,
                     "min_font_pt_pdf": pdf_min, "ok_ge_8pt": bool(mpl_min >= FS and (pdf_min or FS) >= FS)})
    R = pd.DataFrame(rows)
    out = ROOT / "results/b13_figures"
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "font_check.csv", index=False)
    print(R.to_string())


if __name__ == "__main__":
    main()
