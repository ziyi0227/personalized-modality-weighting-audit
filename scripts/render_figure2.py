"""Render Figure 2 from the archived aggregate values at its CRC print size."""
from pathlib import Path
import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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

SUMMARY = json.loads(SOURCE.read_text(encoding="utf-8"))
HEADS = ["PUM", "ATT", "MWN", "GUIDER", "ATTd", "MWNd"]
DATASETS = [("TSV", "o"), ("27K", "s"), ("ML", "D")]
SCALE = 0.8392
WIDTH_PT = 238.5
HEIGHT_PT = 244.09 * SCALE
COLORS = {"blue": "#0072B2", "orange": "#E69F00", "red": "#D55E00", "gray": "#999999"}

def gap(dataset, head, contrast):
    values = SUMMARY[dataset]["heads"][head]["pair_acc"]
    return 100 * values[contrast] / values["gm_bpr"]

with plt.rc_context({
    "font.family": "DejaVu Serif",
    "font.size": 9.2,
    "axes.linewidth": 0.8 * SCALE,
    "axes.edgecolor": "#333333",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.7 * SCALE,
    "ytick.major.width": 0.7 * SCALE,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}):
    fig = plt.figure(figsize=(WIDTH_PT / 72, HEIGHT_PT / 72))
    ax = fig.add_axes([0.215, 0.195, 0.755, 0.77])
    coordinates = []
    for dataset, marker in DATASETS:
        for head in HEADS:
            x = gap(dataset, head, "real_minus_GM")
            y = gap(dataset, head, "real_minus_shuf")
            highlight = dataset == "27K" and head == "ATT"
            color = COLORS["red"] if highlight else COLORS["orange"] if head in ("ATT", "MWN") else COLORS["blue"]
            ax.scatter(
                x, y, marker=marker, s=(55 if highlight else 32) * SCALE ** 2,
                facecolor=color, edgecolor="black", linewidth=0.6 * SCALE,
                zorder=5 if highlight else 3, alpha=0.9,
            )
            coordinates.append({"dataset": dataset, "head": head, "x": x, "y": y})

    # Preserve the original data limits, including Matplotlib's 5% margins.
    xs = np.array([point["x"] for point in coordinates])
    ys = np.array([point["y"] for point in coordinates])
    ax.set_xlim(xs.min() - np.ptp(xs) * .05, xs.max() + np.ptp(xs) * .05)
    ax.set_ylim(ys.min() - np.ptp(ys) * .05, ys.max() + np.ptp(ys) * .05)
    ax.set_xticks([-40, -20, 0, 20])
    ax.set_yticks([0, 20, 40, 60, 80, 100, 120])
    ax.axhline(0, color=COLORS["gray"], lw=0.7 * SCALE, ls="--", zorder=1)
    ax.axvline(0, color=COLORS["gray"], lw=0.7 * SCALE, ls="--", zorder=1)

    ax.set_xlabel("Utility gap  real−GM\n(% of content gain)", labelpad=3)
    ax.set_ylabel("Identifiability gap  real−shuf\n(% of content gain)", labelpad=4)
    ax.tick_params(labelsize=9.2, pad=2, length=2.5)

    ax.annotate(
        "ATT\n(KuaiRand-27K)",
        xy=(gap("27K", "ATT", "real_minus_GM"), gap("27K", "ATT", "real_minus_shuf")),
        xytext=(0.98, 0.86), textcoords="axes fraction",
        fontsize=9.2, ha="right", va="top", color="#A64100",
        arrowprops=dict(arrowstyle="->", color=COLORS["red"], lw=0.9 * SCALE),
    )
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["blue"],
               markeredgecolor="black", label="independent-emb head", ms=6 * SCALE),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["orange"],
               markeredgecolor="black", label="shared-pᵤ gate head", ms=6 * SCALE),
    ]
    legend1 = ax.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(.015, .70),
        fontsize=9.2, handlelength=.65, handletextpad=.3,
        borderaxespad=0, labelspacing=.3,
    )
    ax.add_artist(legend1)
    dataset_handles = [
        Line2D([0], [0], marker=marker, color="none", markerfacecolor="white",
               markeredgecolor="black", label=tag, ms=6 * SCALE)
        for tag, marker in DATASETS
    ]
    ax.legend(
        handles=dataset_handles, loc="upper left", bbox_to_anchor=(.015, .55),
        fontsize=9.2, handlelength=.6, handletextpad=.3,
        borderaxespad=0, columnspacing=.7, ncol=3,
    )
    ax.text(.98, .19, "useful\n(real > GM)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9.2, color="#666666")
    fig.savefig(OUT / "figure2.pdf")
    plt.close(fig)
    (OUT / "figure2_data.json").write_text(
        json.dumps({"source": str(SOURCE), "coordinates": coordinates,
                    "xlim": list(ax.get_xlim()), "ylim": list(ax.get_ylim()),
                    "width_pt": WIDTH_PT, "height_pt": HEIGHT_PT}, indent=2),
        encoding="utf-8",
    )
