"""Render Figure 3 from the same archived values, with corrected labels."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import argparse
ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--output-dir', type=Path, default=ROOT/'build/crc2027/figures')
args = parser.parse_args()
OUT = args.output_dir.resolve()
if OUT == (ROOT/'figs/crc2027').resolve():
    parser.error('Use a separate output directory to preserve final publication exports.')
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT/'figs/agg_summary.json'

S = json.loads(SOURCE.read_text(encoding="utf-8"))
WIDTH = 238.5
HEIGHT = 358.72 * 0.82785
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
     "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9"}
GROUPS = [("ATT", "ATTd"), ("MWN", "MWNd")]

def rs_pct(dataset, head):
    values = S[dataset]["heads"][head]["pair_acc"]
    return 100 * values["real_minus_shuf"] / values["gm_bpr"]

bar_data = [
    ("TSV coupled", [rs_pct("TSV", g[0]) for g in GROUPS], C["blue"], -1.5),
    ("TSV decoupled", [rs_pct("TSV", g[1]) for g in GROUPS], C["sky"], -.5),
    ("27K coupled", [rs_pct("27K", g[0]) for g in GROUPS], C["red"], .5),
    ("27K decoupled", [rs_pct("27K", g[1]) for g in GROUPS], C["orange"], 1.5),
]
alpha = S["dose"]["alpha"]
auroc = S["dose"]["auroc"]
shuffle_pp = [value * 100 for value in S["dose"]["real_minus_shuf"]]

with plt.rc_context({
    "font.family": "DejaVu Serif", "font.size": 9.0,
    "axes.linewidth": .7, "axes.edgecolor": "#333333",
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
}):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    top = fig.add_axes([36 / WIDTH, 165 / HEIGHT, 173 / WIDTH, 110 / HEIGHT])
    bottom = fig.add_axes([36 / WIDTH, 34 / HEIGHT, 173 / WIDTH, 98 / HEIGHT])
    right = bottom.twinx()
    xpos = np.arange(2)
    for label, values, color, offset in bar_data:
        bars = top.bar(xpos + offset * .19, values, .19, label=label,
                       color=color, edgecolor="black", linewidth=.5)
        if "decoupled" in label:
            for rect, value in zip(bars, values):
                # Keep the original integer labels for TSV. Preserve small 27K values.
                value_label = f"{value:.1f}" if label.startswith("27K") else f"{value:.0f}"
                top.text(rect.get_x() + rect.get_width() / 2, max(value, 0) + 3,
                         value_label, ha="center", va="bottom", fontsize=9)
    top.axhline(0, color="black", lw=.6)
    top.set_xlim(-.468, 1.4680000000000002)
    top.set_ylim(-5, 172)
    top.set_xticks(xpos, ["ATT", "MWN"])
    top.set_yticks([0, 50, 100, 150])
    top.set_ylabel("real−shuf (% content gain)", labelpad=3)
    top.set_title("(a) Decoupling the gate input", fontsize=9.2, pad=5)
    top.legend(fontsize=9, loc="upper right", ncol=2, columnspacing=.6,
               handlelength=.9, handletextpad=.3, borderaxespad=.3, labelspacing=.2)
    top.annotate(
        "gate decoupling\ncollapses gap\nto ~0",
        xy=(2 * .19, rs_pct("27K", "ATTd") + 1),
        xytext=(.66, 105), fontsize=9, ha="center", va="center", color="#A64100",
        arrowprops=dict(arrowstyle="->", color=C["red"], lw=.85),
    )
    curve1, = bottom.plot(alpha, auroc, "-o", color=C["green"], ms=4.2, lw=1.5,
                          label="capture AUROC")
    curve2, = right.plot(alpha, shuffle_pp, "-s", color=C["purple"], ms=4.2, lw=1.5,
                         label="real−shuf")
    bottom.axhline(.5, color="#666666", ls=":", lw=.85)
    bottom.set_xlim(.2125, 1.0375)
    bottom.set_ylim(.45, .95)
    right.set_ylim(.21937114000320446, 3.159524381160734)
    bottom.set_xticks(alpha, ["0.25", "0.50", "0.75", "1.00"])
    bottom.set_yticks([.5, .6, .7, .8, .9])
    right.set_yticks([.5, 1, 1.5, 2, 2.5, 3])
    bottom.set_xlabel("implanted preference strength α", labelpad=3)
    bottom.set_ylabel("capture AUROC", color="#006B50", labelpad=3)
    right.set_ylabel("real−shuf (pp)", color="#885078", labelpad=3)
    bottom.tick_params(axis="y", colors="#006B50", pad=2)
    right.tick_params(axis="y", colors="#885078", pad=2)
    bottom.tick_params(axis="x", pad=2)
    bottom.set_title("(b) Instrument sensitivity (signal implants)", fontsize=9.2, pad=8)
    bottom.legend(handles=[curve1, curve2], fontsize=9, loc="upper left",
                  handlelength=1.6, handletextpad=.4, borderaxespad=.3, labelspacing=.2)
    fig.savefig(OUT / "figure3.pdf")
    plt.close(fig)

(OUT / "figure3_data.json").write_text(json.dumps({
    "source": str(SOURCE),
    "bars": {label: values for label, values, _, _ in bar_data},
    "alpha": alpha, "capture_auroc": auroc, "real_minus_shuf_pp": shuffle_pp,
    "size_pt": [WIDTH, HEIGHT],
    "ranges": {"top_x": [-.468, 1.4680000000000002], "top_y": [-5, 172],
               "bottom_x": [.2125, 1.0375], "auroc_y": [.45, .95],
               "shuffle_y": [.21937114000320446, 3.159524381160734]},
}, ensure_ascii=False, indent=2), encoding="utf-8")
