#!/usr/bin/env python3
"""Aggregate stage5_seed*.json across seeds: per-arm pairAcc, and a paired t-test
on every contrast found in the runs. Contrasts are discovered dynamically so this
works for any subset of audited per-user heads (PUM / ATT / MWN / GUIDER).

Decisive per head H: <H>real_minus_<H>shuf. If ~0 and not significant (or
significant but negligible vs GM_minus_BPR), the per-user weight<->user binding of
head H carries no useful personalization. Benjamini-Hochberg FDR is applied across
the decisive contrasts (one per head) to control for testing multiple mechanisms.

Usage:  CF_WORK=./work_tsv python stage5_agg.py
"""
import glob, json, os, re
import numpy as np

WORK = os.environ.get("CF_WORK", "./work")


def paired_t(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float("nan"), float("nan")
    m, sd = x.mean(), x.std(ddof=1)
    if sd == 0:
        return (float("inf") if m != 0 else 0.0), (0.0 if m != 0 else 1.0)
    t = m / (sd / np.sqrt(n))
    try:
        from scipy import stats
        p = 2 * stats.t.sf(abs(t), n - 1)
    except Exception:
        p = 2 * (1 - 0.5 * (1 + np.math.erf(abs(t) / np.sqrt(2))))
    return float(t), float(p)


def bh_fdr(pairs):
    """Benjamini-Hochberg: pairs = [(name, p)]. Returns {name: q}."""
    items = [(n, p) for n, p in pairs if np.isfinite(p)]
    m = len(items)
    if not m:
        return {}
    items.sort(key=lambda z: z[1])
    q = {}
    prev = 1.0
    for i in range(m - 1, -1, -1):
        n, p = items[i]
        val = min(prev, p * m / (i + 1))
        q[n] = val; prev = val
    return q


def main():
    files = sorted(f for f in glob.glob(os.path.join(WORK, "stage5_seed*.json"))
                   if "_implant" not in os.path.basename(f))
    assert files, f"no natural stage5_seed*.json in {WORK}"
    runs = [json.load(open(f)) for f in files]
    seeds = [r["args"]["seed"] for r in runs]
    heads = runs[0].get("heads", ["PUM"])
    print(f"aggregating {len(runs)} seeds: {seeds}  heads: {heads}\n")

    arms = list(runs[0]["metrics"].keys())
    print("pairAcc by arm (mean +- std):")
    for a in arms:
        v = [r["metrics"][a]["pair_acc"] for r in runs]
        print(f"  {a:12s} {np.mean(v):.4f} +- {np.std(v, ddof=1):.4f}")
    print()

    all_c = list(runs[0]["contrasts"].keys())
    gm = [r["contrasts"]["GM_minus_BPR"] for r in runs]
    gm_mean = float(np.mean(gm))
    decisive_re = re.compile(r"^(\w+)real_minus_\1shuf$")
    decisive = [c for c in all_c if decisive_re.match(c)]

    print("contrasts (mean +- std ; paired t ; p):")
    stats_by_c = {}
    for c in all_c:
        v = [r["contrasts"][c] for r in runs]
        t, p = paired_t(v)
        stats_by_c[c] = (float(np.mean(v)), float(np.std(v, ddof=1)), t, p)
        tag = "  <-- DECISIVE" if c in decisive else ""
        print(f"  {c:34s} {np.mean(v):+.4f} +- {np.std(v, ddof=1):.4f}  "
              f"t={t:+.2f} p={p:.3f}{tag}")

    # BH-FDR across the decisive contrasts (one per head)
    q = bh_fdr([(c, stats_by_c[c][3]) for c in decisive])
    print("\ndecisive contrasts, BH-FDR across heads + effect size vs GM_minus_BPR:")
    for c in decisive:
        mean, sd, t, p = stats_by_c[c]
        frac = mean / gm_mean if gm_mean else float("nan")
        print(f"  {c:34s} mean={mean:+.4f}  p={p:.3f}  q(FDR)={q.get(c, float('nan')):.3f}"
              f"  = {frac*100:+.1f}% of GM_minus_BPR")
    print("\nreading: GM-BPR>0 => modality content helps (a single global weight suffices);")
    print("  per head, <H>real-<H>shuf ~0 (or tiny vs GM-BPR) => no useful per-user personalization.")

    # ---- multi-metric consistency: real-GM (usefulness) & real-shuf (identifiability)
    #      recomputed on NDCG@20 and Recall@20 straight from the per-arm metrics, so
    #      the verdict does not hinge on pairAcc alone. -----------------------------
    audited = [h for h in heads if f"{h}-real" in arms]
    print("\nmulti-metric consistency (mean paired diff across seeds ; p):")
    for metric in ("pair_acc", "ndcg", "recall"):
        print(f"  [{metric}]")
        for H in audited:
            rg = [r["metrics"][f"{H}-real"][metric] - r["metrics"]["GM"][metric] for r in runs]
            rs = [r["metrics"][f"{H}-real"][metric] - r["metrics"][f"{H}-shuf"][metric] for r in runs]
            tg, pg = paired_t(rg); ts, ps = paired_t(rs)
            print(f"    {H:8s} real-GM={np.mean(rg):+.4f} (p={pg:.3f})   "
                  f"real-shuf={np.mean(rs):+.4f} (p={ps:.3f})")
    print("  verdict holds iff real-GM<=0 across metrics while real-shuf may stay large"
          " (identifiability != usefulness).")

    # ---- H2 cold-start test: does per-user weighting earn its keep where the
    #      collaborative path cannot absorb the preference (cold / low-activity
    #      users)? Slice real-GM by activity decile (d0=coldest .. d9=hottest).
    #      H2 predicts real-GM>0 concentrated in low deciles. Skips old JSONs
    #      (no decile_acc) for backward compatibility. --------------------------
    if all(r["metrics"].get("GM", {}).get("decile_acc") for r in runs):
        def slice_by_decile(a_arm, b_arm):
            rows = {}
            for H in audited:
                cells, d0 = [], None
                for d in range(10):
                    diffs = [r["metrics"][a_arm(H)]["decile_acc"][d]
                             - r["metrics"][b_arm(H)]["decile_acc"][d] for r in runs]
                    diffs = [x for x in diffs if np.isfinite(x)]
                    cells.append(f"{np.mean(diffs):+.3f}" if diffs else "   .  ")
                    if d == 0 and len(diffs) >= 2:
                        d0 = diffs
                rows[H] = (cells, paired_t(d0)[1] if d0 else float("nan"))
            return rows
        print("\nH2 cold-start slice: real-GM by activity decile"
              " (d0=coldest .. d9=hottest ; per-pair pairAcc):")
        for H, (cells, p0) in slice_by_decile(lambda h: f"{h}-real",
                                              lambda h: "GM").items():
            print(f"    {H:8s} " + " ".join(f"{c:>6s}" for c in cells) + f"   | d0 p={p0:.3f}")
        print("    (H2: real-GM>0 should concentrate in low deciles / cold users;"
              " flat => H1 signal-level cause dominates)")
        print("\nH2 cold-start slice: real-shuf by activity decile (same layout):")
        for H, (cells, _) in slice_by_decile(lambda h: f"{h}-real",
                                             lambda h: f"{h}-shuf").items():
            print(f"    {H:8s} " + " ".join(f"{c:>6s}" for c in cells))


if __name__ == "__main__":
    main()
