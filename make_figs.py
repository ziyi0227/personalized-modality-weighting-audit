#!/usr/bin/env python3.11
# -*- coding: utf-8 -*-
"""Aggregate both corpora (5 seeds) and render the publication figures
F1 (dissociation main plot) and F2 (decoupling + dose-response, two panels).
Reads: phase3_tsv_backup/stage5_seed*.json, work_27k/stage5_seed*.json,
       work_tsv/stage5_seed0_implant*.json
Writes: results/figs/fig1_dissociation.pdf
        results/figs/fig2_decouple_dose.pdf
        results/figs/agg_summary.json  (numbers consumed by the Results tables)
"""
import json, glob, os, numpy as np
from scipy import stats

ROOT = "."
DATA = "results"
OUT = os.path.join(ROOT, "figs"); os.makedirs(OUT, exist_ok=True)
HEADS = ["PUM", "ATT", "MWN", "GUIDER", "ATTd", "MWNd"]
METS = ["pair_acc", "ndcg", "recall"]

def load_seeds(pattern):
    fs = sorted(glob.glob(pattern))
    return [json.load(open(f)) for f in fs]

def col(ds, keypath):
    """Pull one value per seed; keypath=(metrics/contrasts, ...). Returns np array."""
    out = []
    for d in ds:
        cur = d
        for k in keypath:
            cur = cur[k]
        out.append(cur)
    return np.array(out, dtype=float)

def paired(a, b):
    """Paired t-test: returns (mean_diff, p)."""
    diff = a - b
    if np.allclose(diff, 0):
        return float(diff.mean()), 1.0
    t, p = stats.ttest_rel(a, b)
    return float(diff.mean()), float(p)

def summarize(tag, pattern):
    ds = load_seeds(pattern)
    n = len(ds)
    gm_bpr = np.array([d["contrasts"]["GM_minus_BPR"] for d in ds])
    S = {"n": n, "GM_minus_BPR": {"mean": float(gm_bpr.mean()), "p": paired(
        col(ds, ["metrics", "GM", "pair_acc"]), col(ds, ["metrics", "BPR", "pair_acc"]))[1]}}
    S["heads"] = {}
    for h in HEADS:
        hd = {}
        for m in METS:
            real = col(ds, ["metrics", f"{h}-real", m])
            shuf = col(ds, ["metrics", f"{h}-shuf", m])
            gm = col(ds, ["metrics", "GM", m])
            rg_mean, rg_p = paired(real, gm)
            rs_mean, rs_p = paired(real, shuf)
            hd[m] = {"real_minus_GM": rg_mean, "rg_p": rg_p,
                     "real_minus_shuf": rs_mean, "rs_p": rs_p,
                     "gm_bpr": float(gm_bpr.mean()) if m == "pair_acc" else
                     float((col(ds, ["metrics", "GM", m]) - col(ds, ["metrics", "BPR", m])).mean())}
        S["heads"][h] = hd
    return S

def dose_series():
    xs = [0.25, 0.5, 0.75, 1.0]
    auroc, rs = [], []
    for a in xs:
        f = f"{DATA}/work_tsv/stage5_seed0_implant{a if a!=0.5 and a!=1.0 else str(a)}.json"
        # file names are 0.25 / 0.5 / 0.75 / 1.0
        fn = {0.25: "0.25", 0.5: "0.5", 0.75: "0.75", 1.0: "1.0"}[a]
        d = json.load(open(f"{DATA}/work_tsv/stage5_seed0_implant{fn}.json"))
        cap = d["capture_auroc"]
        cap = cap["PUM"] if isinstance(cap, dict) else float(cap)
        auroc.append(cap)
        rs.append(d["contrasts"]["PUMreal_minus_PUMshuf"])
    return xs, auroc, rs

TSV = summarize("TSV", f"{DATA}/phase3_tsv_backup/stage5_seed*.json")
K27 = summarize("27K", f"{DATA}/work_27k/stage5_seed*.json")
ML  = summarize("ML",  f"{DATA}/phase3_microlens_backup/stage5_seed*.json")
AB  = summarize("AB",  f"{DATA}/phase3_amazon_baby_backup/stage5_seed*.json")
dx, dauroc, drs = dose_series()

json.dump({"TSV": TSV, "27K": K27, "ML": ML, "AB": AB,
           "dose": {"alpha": dx, "auroc": dauroc, "real_minus_shuf": drs}},
          open(f"{OUT}/agg_summary.json", "w"), indent=2)
print("SUMMARY WRITTEN")

# ============ plotting ============
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 9, "axes.linewidth": 0.8, "axes.edgecolor": "#333333",
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "legend.frameon": False, "figure.dpi": 300,
    "mathtext.fontset": "cm",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
# colorblind-safe palette (Okabe-Ito)
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
     "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
     "gray": "#999999", "black": "#000000"}

def pct(head_dict, key):
    """Express real-GM or real-shuf as a percentage of GM-BPR (pair_acc)."""
    g = head_dict["pair_acc"]["gm_bpr"]
    return 100.0 * head_dict["pair_acc"][key] / g

# ---------- FIG 1: dissociation main plot ----------
fig, ax = plt.subplots(figsize=(3.5, 3.0))
mk = {"TSV": "o", "27K": "s", "ML": "D"}
datasets = [("TSV", TSV), ("27K", K27), ("ML", ML)]
for tag, S in datasets:
    for h in HEADS:
        x = pct(S["heads"][h], "real_minus_GM")
        y = pct(S["heads"][h], "real_minus_shuf")
        shared_gate = h in ("ATT", "MWN")
        color = C["red"] if (tag == "27K" and h == "ATT") else (
            C["orange"] if shared_gate else C["blue"])
        ax.scatter(x, y, marker=mk[tag], s=55 if (tag == "27K" and h == "ATT") else 32,
                   facecolor=color, edgecolor="black", linewidth=0.6,
                   zorder=5 if (tag == "27K" and h == "ATT") else 3, alpha=0.9)
# quadrant lines
ax.axhline(0, color=C["gray"], lw=0.7, ls="--", zorder=1)
ax.axvline(0, color=C["gray"], lw=0.7, ls="--", zorder=1)
# highlight/annotate 27K-ATT
ax_x = pct(K27["heads"]["ATT"], "real_minus_GM")
ax_y = pct(K27["heads"]["ATT"], "real_minus_shuf")
ax.annotate("ATT (KuaiRand-27K):\nidentifiable but useless",
            xy=(ax_x, ax_y), xytext=(-2, 108),
            fontsize=7.0, ha="left", va="center", color=C["red"],
            arrowprops=dict(arrowstyle="->", color=C["red"], lw=0.9))
ax.set_xlabel(r"Utility gap  real$-$GM  (% of content gain)")
ax.set_ylabel(r"Identifiability gap  real$-$shuf  (% of content gain)")
# legend
from matplotlib.lines import Line2D
leg = [Line2D([0],[0],marker="o",color="w",markerfacecolor=C["blue"],markeredgecolor="k",label="independent-emb head",ms=6),
       Line2D([0],[0],marker="o",color="w",markerfacecolor=C["orange"],markeredgecolor="k",label="shared-$p_u$ gate head",ms=6),
       Line2D([0],[0],marker="o",color="w",markerfacecolor="w",markeredgecolor="k",label="TSV (○) / 27K (□) / ML (◇)",ms=6)]
ax.legend(handles=leg, loc="center left", bbox_to_anchor=(0.02, 0.60),
          fontsize=6.3, handletextpad=0.3)
# region label
ax.text(0.97, 0.03, "useful\n(real$>$GM)", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=6.5, color=C["gray"])
plt.tight_layout(pad=0.4)
plt.savefig(f"{OUT}/fig1_dissociation.pdf", bbox_inches="tight")
plt.savefig(f"{OUT}/fig1_dissociation.png", bbox_inches="tight", dpi=200)
plt.close()
print("FIG1 DONE")

# ---------- FIG 2: decoupling + dose-response, single-column, stacked ----------
fig, (axT, axB) = plt.subplots(2, 1, figsize=(3.35, 4.9))
# top (a): real-shuf before/after decoupling (% content gain), ATT->ATTd, MWN->MWNd, both corpora
groups = [("ATT", "ATTd"), ("MWN", "MWNd")]
xlab = ["ATT", "MWN"]
width = 0.19
xpos = np.arange(len(groups))
def rs_pct(S, h): return pct(S["heads"][h], "real_minus_shuf")
bars = [
    ("TSV coupled",  [rs_pct(TSV, g[0]) for g in groups], C["blue"], -1.5),
    ("TSV decoupled",[rs_pct(TSV, g[1]) for g in groups], C["sky"], -0.5),
    ("27K coupled",  [rs_pct(K27, g[0]) for g in groups], C["red"], 0.5),
    ("27K decoupled",[rs_pct(K27, g[1]) for g in groups], C["orange"], 1.5),
]
for lab, vals, c, off in bars:
    b = axT.bar(xpos + off*width, vals, width, label=lab, color=c,
                edgecolor="black", linewidth=0.5)
    if "decoupled" in lab:
        for rect, v in zip(b, vals):
            axT.text(rect.get_x() + rect.get_width()/2, max(v, 0) + 3.0,
                     f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, color="black")
axT.axhline(0, color="black", lw=0.7)
axT.set_xticks(xpos); axT.set_xticklabels(xlab, fontsize=9)
axT.set_ylabel(r"real$-$shuf (% content gain)", fontsize=8.5)
axT.set_ylim(-5, 172)
axT.set_title("(a) Decoupling the gate input", fontsize=9.5)
axT.legend(fontsize=6.6, loc="upper right", ncol=2, columnspacing=0.8,
           handlelength=1.2, handletextpad=0.4)
x_attd = 0 + 1.5*width
axT.annotate("gate decoupling\ncollapses gap to ~0",
             xy=(x_attd, rs_pct(K27, "ATTd") + 2), xytext=(0.60, 88),
             fontsize=7.2, ha="center", va="center", color=C["red"],
             arrowprops=dict(arrowstyle="->", color=C["red"], lw=1.0))
ax2 = axB.twinx()
l1, = axB.plot(dx, dauroc, "-o", color=C["green"], ms=5, lw=1.8, label="capture AUROC")
l2, = ax2.plot(dx, [r*100 for r in drs], "-s", color=C["purple"], ms=5, lw=1.8,
               label=r"real$-$shuf")
axB.axhline(0.5, color="#666666", ls=":", lw=1.0)
axB.set_xlabel(r"implanted preference strength $\alpha$", fontsize=8.5)
axB.set_ylabel("capture AUROC", color=C["green"], fontsize=8.5)
ax2.set_ylabel(r"real$-$shuf (pp $\times$100)", color=C["purple"], fontsize=8.5)
axB.tick_params(axis="y", colors=C["green"], labelsize=8)
ax2.tick_params(axis="y", colors=C["purple"], labelsize=8)
axB.tick_params(axis="x", labelsize=8)
axB.set_xticks(dx)
axB.set_title("(b) Instrument sensitivity (signal implants)", fontsize=9.5)
axB.legend(handles=[l1, l2], fontsize=7.2, loc="upper left")
axB.set_ylim(0.45, 0.95)
plt.tight_layout(pad=0.5, h_pad=1.2)
plt.savefig(f"{OUT}/fig2_decouple_dose.pdf", bbox_inches="tight")
plt.savefig(f"{OUT}/fig2_decouple_dose.png", bbox_inches="tight", dpi=200)
plt.close()
print("FIG2 DONE")
print("ALL DONE ->", OUT)
