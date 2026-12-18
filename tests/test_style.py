import matplotlib.pyplot as plt

from figs import style


def test_savefig_writes_pdf_and_png(tmp_path):
    style.apply()
    fig, ax = plt.subplots(figsize=(style.SINGLE, 2))
    ax.plot([0, 1], [0, 1], color=style.COLORS["lgbm_delta"])
    paths = style.savefig(fig, "t", out_dir=tmp_path)
    assert {p.suffix for p in paths} == {".pdf", ".png"}
    assert all(p.stat().st_size > 0 for p in paths)


def test_proposed_methods_share_one_color():
    c = style.COLORS
    assert c["lgbm_delta"] == c["hybrid"] == c["aci"] == c["gated_lgbm_aci"]
