# -*- coding: utf-8 -*-
"""Generate the three audit tables as LaTeX directly from the 5-seed results:
 T1 content gain GM-BPR (three metrics, each with a raw paired-t -- a reference
    gain, not part of a multiple-comparison family);
 T2 real-GM utility matrix (6 heads x 3 datasets x 3 metrics; stars = per-column
    BH-FDR q across the 6 heads);
 T3 real-shuf identifiability (6 heads x 3 datasets, PairAcc; stars = per-dataset
    BH-FDR q across the 6 heads).
Star semantics: q<.001 ***, q<.01 **, q<.05 * (T2/T3); T1 uses raw p at the same
thresholds. Data source is the stable backup, matching the paper tables exactly."""
import json, glob, numpy as np
from scipy import stats
ROOT = "results"
HEADS = ["PUM", "ATT", "MWN", "GUIDER", "ATTd", "MWNd"]
METS = ["pair_acc", "ndcg", "recall"]
SRC = {"TSV": f"{ROOT}/phase3_tsv_backup/stage5_seed*.json",
       "27K": f"{ROOT}/phase3_27k_prewGMc_backup/stage5_seed*.json",
       "ML":  f"{ROOT}/phase3_microlens_backup/stage5_seed*.json",
       "AB":  f"{ROOT}/phase3_amazon_baby_backup/stage5_seed*.json"}
TAGS = ["TSV", "27K", "ML", "AB"]
NAMES = {"TSV": "Tsinghua ShortVideo", "27K": "KuaiRand-27K", "ML": "MicroLens-100k", "AB": "Amazon-Baby"}
DAT = {k: [json.load(open(f)) for f in sorted(glob.glob(v)) if "_implant" not in f]
       for k, v in SRC.items()}

def arr(ds, key, m): return np.array([d["metrics"][key][m] for d in ds])
def sgn(v): return ("$+$" if v >= 0 else "$-$") + "%.2f" % abs(v)
def star(p): return "$^{***}$" if p < .001 else ("$^{**}$" if p < .01 else ("$^{*}$" if p < .05 else ""))
def paired(a, b):
    if np.allclose(a - b, 0): return 0.0, 1.0
    t, p = stats.ttest_rel(a, b); return float((a - b).mean()), float(p)

def bh_fdr(ps):
    """Benjamini-Hochberg over a list of p-values; returns list of q in same order."""
    ps = np.asarray(ps, float); m = len(ps)
    order = np.argsort(ps); q = np.empty(m); prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        prev = min(prev, ps[i] * m / (rank + 1)); q[i] = prev
    return q.tolist()

# ---------- T1: content gain GM-BPR, raw p per metric ----------
print("% ===== Table 1: content gain (GM - BPR), pp; raw paired-t =====")
print(r"\begin{tabular}{lccc}")
print(r"\toprule"); print(r"Dataset & PairAcc & NDCG & Recall \\"); print(r"\midrule")
for tag in TAGS:
    ds = DAT[tag]; cells = []
    for m in METS:
        dd, p = paired(arr(ds, "GM", m), arr(ds, "BPR", m))
        cells.append(sgn(dd * 100) + star(p))
    print(r"%s & %s \\" % (NAMES[tag], " & ".join(cells)))
print(r"\bottomrule"); print(r"\end{tabular}"); print()

# ---------- T2: real-GM matrix, per-column BH-FDR across 6 heads ----------
ncols = len(TAGS) * len(METS)
print("% ===== Table 2: utility gap real-GM (pp); stars = per-column BH-FDR q across 6 heads =====")
print(r"\begin{tabular}{l" + "c" * ncols + "}")
print(r"\toprule")
header1 = " & ".join(r"\multicolumn{3}{c}{%s}" % NAMES[t] for t in TAGS)
print(r"& " + header1 + r" \\")
cmidrules = " ".join(r"\cmidrule(lr){%d-%d}" % (2 + i*3, 4 + i*3) for i in range(len(TAGS)))
print(cmidrules)
print(r"Head & " + " & ".join(["PairAcc & NDCG & Recall"] * len(TAGS)) + r" \\")
print(r"\midrule")
col = {}
for tag in TAGS:
    ds = DAT[tag]
    for m in METS:
        mp = [paired(arr(ds, f"{h}-real", m), arr(ds, "GM", m)) for h in HEADS]
        means = [x[0] for x in mp]; qs = bh_fdr([x[1] for x in mp])
        col[(tag, m)] = (means, qs)
for hi, h in enumerate(HEADS):
    cells = []
    for tag in TAGS:
        for m in METS:
            means, qs = col[(tag, m)]
            cells.append(sgn(means[hi] * 100) + star(qs[hi]))
    hlab = h[:-1] + "$_d$" if h.endswith("d") else h
    print(r"%s & %s \\" % (hlab, " & ".join(cells)))
print(r"\bottomrule"); print(r"\end{tabular}"); print()

# ---------- T3: real-shuf identifiability, PairAcc, per-dataset BH-FDR across 6 heads ----------
print("% ===== Table 3: identifiability gap real-shuf (PairAcc, pp + %gain); stars = per-dataset BH-FDR q across 6 heads =====")
print(r"\begin{tabular}{l" + "cc" * len(TAGS) + "}")
print(r"\toprule")
header1 = " & ".join(r"\multicolumn{2}{c}{%s}" % NAMES[t] for t in TAGS)
print(r"& " + header1 + r" \\")
cmidrules = " ".join(r"\cmidrule(lr){%d-%d}" % (2 + i*2, 3 + i*2) for i in range(len(TAGS)))
print(cmidrules)
print(r"Head & " + " & ".join([r"pp & \%gain"] * len(TAGS)) + r" \\")
print(r"\midrule")
shuf = {}
for tag in TAGS:
    ds = DAT[tag]
    gmgain = paired(arr(ds, "GM", "pair_acc"), arr(ds, "BPR", "pair_acc"))[0]
    mp = [paired(arr(ds, f"{h}-real", "pair_acc"), arr(ds, f"{h}-shuf", "pair_acc")) for h in HEADS]
    means = [x[0] for x in mp]; qs = bh_fdr([x[1] for x in mp])
    shuf[tag] = (means, qs, gmgain)
for hi, h in enumerate(HEADS):
    cells = []
    for tag in TAGS:
        means, qs, gmgain = shuf[tag]
        pp = means[hi] * 100; pct = (means[hi] / gmgain * 100) if gmgain else float("nan")
        cells.append(sgn(pp) + star(qs[hi])); cells.append("%.1f" % pct)
    hlab = h[:-1] + "$_d$" if h.endswith("d") else h
    print(r"%s & %s \\" % (hlab, " & ".join(cells)))
print(r"\bottomrule"); print(r"\end{tabular}")
