#!/usr/bin/env python3
"""Aggregate supplementary experiments: LightGCN(TSV x3), ML/AB dose, ML GMc(x5)."""
import json, glob, math
import numpy as np

ROOT = "results"

def t_one(xs):
    xs = np.array(xs, float)
    n = len(xs)
    if n < 2 or xs.std(ddof=1) == 0:
        return float("nan")
    t = xs.mean() / (xs.std(ddof=1) / math.sqrt(n))
    return t

def p_from_t(t, df):
    try:
        from scipy import stats
        return 2 * stats.t.sf(abs(t), df)
    except Exception:
        return float("nan")

print("=" * 70)
print("1) LightGCN backbone (TSV, 3 seeds, BPR/GM/ATT/MWN)")
print("=" * 70)
files = sorted(glob.glob(f"{ROOT}/phase3_lgcn_tsv_backup/stage5_lgcn_seed*.json"))
per = {}
mets = {}
for f in files:
    d = json.load(open(f))
    for k, v in d["contrasts"].items():
        per.setdefault(k, []).append(v)
    for mk, mv in d["metrics"].items():
        for ik in ("pair_acc", "ndcg", "recall"):
            if ik in mv:
                mets.setdefault((mk, ik), []).append(mv[ik])
for k in sorted(per):
    xs = per[k]
    t = t_one(xs)
    p = p_from_t(t, len(xs) - 1)
    print(f"  {k:28s} mean={np.mean(xs):+.4f}  sd={np.std(xs,ddof=1):.4f}  "
          f"seeds={[round(x,4) for x in xs]}  t={t:.2f} p={p:.3f}")
print("  -- absolute metrics (mean over 3 seeds) --")
for (mk, ik) in sorted(mets):
    print(f"  {mk:12s} {ik:9s} {np.mean(mets[(mk,ik)]):.4f}")

for tag, sub in (("MicroLens", "phase3_microlens_dose_backup"),
                 ("AmazonBaby", "phase3_amazon_baby_dose_backup")):
    print("=" * 70)
    print(f"2) Dose-response implant ({tag}, seed0, PUM)")
    print("=" * 70)
    for f in sorted(glob.glob(f"{ROOT}/{sub}/stage5_seed0_implant*.json"),
                    key=lambda x: float(x.split("implant")[1].replace(".json", ""))):
        d = json.load(open(f))
        a = d["args"].get("implant")
        auroc = None
        for key in ("implant_auroc", "capture_auroc", "auroc"):
            if key in d:
                auroc = d[key]
        gi = d.get("glob_info", {})
        for h, v in gi.items():
            if isinstance(v, dict) and "implant_auroc" in v:
                auroc = v["implant_auroc"]
        c = d["contrasts"]
        rs = {k: v for k, v in c.items() if "shuf" in k}
        rg = {k: v for k, v in c.items() if "minus_GM" in k}
        print(f"  alpha={a}: AUROC={auroc}  real-shuf={ {k: round(v,4) for k,v in rs.items()} }")
        print(f"           real-GM={ {k: round(v,4) for k,v in rg.items()} }")
        if auroc is None:
            print("           [keys]", list(d.keys()), {h: list(v.keys()) for h, v in gi.items()})

print("=" * 70)
print("3) ML GMc capacity baseline (5 seeds)")
print("=" * 70)
gk = {}
for f in sorted(glob.glob(f"{ROOT}/phase3_microlens_gmc_backup/stage5_seed*.json")):
    d = json.load(open(f))
    m = d["metrics"]
    for ik in ("pair_acc", "ndcg", "recall"):
        if "GMc" in m and "GM" in m:
            gk.setdefault(("GMc_minus_GM", ik), []).append(m["GMc"][ik] - m["GM"][ik])
        if "GM" in m and "BPR" in m:
            gk.setdefault(("GM_minus_BPR", ik), []).append(m["GM"][ik] - m["BPR"][ik])
for k in sorted(gk):
    xs = gk[k]
    t = t_one(xs)
    p = p_from_t(t, len(xs) - 1)
    print(f"  {k[0]:14s} {k[1]:9s} mean={np.mean(xs):+.4f} sd={np.std(xs,ddof=1):.4f} "
          f"t={t:.2f} p={p:.3f}  n={len(xs)}")
print("AGG_SUPP_DONE")
