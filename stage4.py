#!/usr/bin/env python3
"""CrossFit-Disagree Stage-4: SIGNAL-IMPLANT life-or-death test.

Today's 27K result was a clean NEGATIVE: on natural KuaiRand the shuffled-cert
control matched the real-cert (M2), and contamination AUROC ~0.52 (M3). Two
suspects remain: (a) the METHOD cannot exploit user-specific reliability even
when it exists, or (b) the DATA simply carries too weak a user-specific modal
signal. This script adjudicates by IMPLANTING a controllable ground-truth
signal and checking whether the method recovers it.

Design (the mirror image of stage3's pollution):
  * Split users in half. Half are "tag-driven", half are "music-driven".
  * For a driven user, an implanted pair's preference direction is forced to
    agree with a fixed linear ORACLE over that user's driver modality's features
    (score_m(v)=F_m[v] . w_m). So the preferred item is the one the driver
    modality ranks higher -- the user's choice becomes a deterministic function
    of ONE modality, and the two halves' best modality are OPPOSITE.
  * alpha in {0,0.5,1} = fraction of a user's pairs that get the implant. The
    signal is PERSISTENT across all 3 envs (it is the user's true mechanism, so
    it should be detectable -- unlike stage3's persistent NOISE at pi=1).

Because the two halves have opposite best modalities, NO single global modality
weighting can serve both -- the shuffled-cert control (which destroys the
user<->modality correspondence while keeping marginals) MUST lose to real-cert
if the method works at all. That is the whole point.

We report, per alpha:
  * capture AUROC: can (r_tag - r_music) separate tag-driven from music-driven
    users? (does the certificate see the implanted signal at all)
  * cleanEnv2-implant pairAcc for BPR / real-cert / shuffled-cert, and the
    advantages adv_real, adv_shuf.

Verdict at alpha=1:
  METHOD_OK  if capture AUROC clearly > 0.5 AND adv_real > 1.3*max(adv_shuf,0):
             the method DOES exploit user-specific certs when the signal is
             strong -> today's negative is a DATA problem -> switch datasets.
  METHOD_FAIL otherwise: even a hand-planted strong signal can't be exploited
             -> the method/estimator is the problem -> fix method or change topic.

Usage:
  python stage4.py --seed 0 [--alphas 0.0,0.5,1.0] [--epochs 20 --lam 1.0 --temp 0.1]
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import stage1 as S1
import stage2 as S2
import stage3 as S3

WORK = os.environ.get("CF_WORK", "./work")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def std_auroc(y, s):
    """Standard AUROC: probability a positive (y=1) has HIGHER score s."""
    y = np.asarray(y); s = np.asarray(s)
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    npos = y.sum(); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def assign_drivers(n_users, seed):
    """Half users driven by modality 0 (tag), half by modality 1 (music)."""
    rng = np.random.RandomState(7000 + seed)
    drv = np.full(n_users, -1, dtype=np.int64)
    order = rng.permutation(n_users)
    half = n_users // 2
    drv[order[:half]] = 0        # tag-driven
    drv[order[half:]] = 1        # music-driven
    return drv


def implant_pairs(pairs, driver, oscore, mod_list, alpha, seed):
    """Force preference direction of implanted pairs to match the user's driver
    modality oracle. Persistent across all envs. Returns per-env implanted pairs."""
    rng = np.random.RandomState(9000 + seed)
    out = {}
    for e in range(3):
        P = pairs[e]
        if len(P) == 0:
            out[e] = P.copy(); continue
        u = P[:, 0]; vi = P[:, 1].copy(); vj = P[:, 2].copy()
        do = rng.random(len(P)) < alpha
        for mi in (0, 1):                                   # tag, music drivers
            sel = do & (driver[u] == mi)
            if not sel.any():
                continue
            os_ = oscore[mod_list[mi]]
            idx = np.where(sel)[0]
            swap = os_[vi[idx]] < os_[vj[idx]]              # ensure vi = oracle-preferred
            sw = idx[swap]
            vi[sw], vj[sw] = vj[sw].copy(), vi[sw].copy()
        out[e] = np.stack([u, vi, vj], axis=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alphas", default="0.0,0.5,1.0")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=0.1)
    args = ap.parse_args()
    seed = args.seed
    np.random.seed(seed); torch.manual_seed(seed)
    alphas = [float(x) for x in args.alphas.split(",")]

    meta = json.load(open(os.path.join(WORK, "meta.json")))
    fz = np.load(os.path.join(WORK, "features.npz"))
    df = pd.read_parquet(os.path.join(WORK, "log.parquet"))
    channels = {"tag": fz["F_tag"], "music": fz["F_music"], "meta": fz["F_meta"]}
    mod_list = list(channels)
    n_users, n_items = meta["n_users"], meta["n_videos"]

    pairs = S1.build_pairs(df)
    driver = assign_drivers(n_users, seed)

    # fixed linear oracle per modality (defines the implanted preference)
    orng = np.random.RandomState(8000 + seed)
    oscore = {}
    for m, F in channels.items():
        w = orng.randn(F.shape[1]).astype(np.float32)
        oscore[m] = (F @ w).astype(np.float32)
    log(f"users tag-driven={int((driver==0).sum())} music-driven={int((driver==1).sum())}")

    # compact item space for MF (items are a fixed subset regardless of alpha)
    mf_items = np.unique(np.concatenate([pairs[e][:, 1:3].ravel() for e in range(3) if len(pairs[e])]))
    n_items_mf = len(mf_items)

    def remap(P):
        Q = P.copy()
        Q[:, 1] = np.searchsorted(mf_items, P[:, 1])
        Q[:, 2] = np.searchsorted(mf_items, P[:, 2])
        return Q
    log(f"MF compact items: {n_items_mf:,} (of {n_items:,})")

    pc = pd.Series(np.concatenate([pairs[0][:, 0], pairs[1][:, 0]])).value_counts()
    activity = np.zeros(n_users, dtype=int)
    if len(pc) > 10:
        activity[pc.index.values] = pd.qcut(pc.rank(method="first"), 10, labels=False).values

    ti = mod_list.index("tag"); mi_ = mod_list.index("music")
    grid = {}
    for alpha in alphas:
        imp = implant_pairs(pairs, driver, oscore, mod_list, alpha, seed)
        imp01 = np.concatenate([imp[0], imp[1]])
        imp_eval = imp[2]
        imp01_mf = remap(imp01); imp_eval_mf = remap(imp_eval)

        certs = S2.compute_certs(channels, imp, n_users, fz, seed)

        # capture: does (r_tag - r_music) separate the two driver halves?
        rt = np.full(n_users, np.nan); rm = np.full(n_users, np.nan)
        rt[certs["tag"].index.values] = certs["tag"].values
        rm[certs["music"].index.values] = certs["music"].values
        valid = ~np.isnan(rt) & ~np.isnan(rm) & (driver >= 0)
        d = (rt - rm)[valid]
        lab = (driver[valid] == 0).astype(int)             # 1 = tag-driven (should have higher d)
        cap_auroc = std_auroc(lab, d) if lab.sum() and (1 - lab).sum() else float("nan")
        mean_d_tag = float(d[lab == 1].mean()); mean_d_music = float(d[lab == 0].mean())

        V_real, cmat = S3.build_V_from_certs(channels, imp01, certs, n_users, seed, args.temp)
        V_shuf, _ = S3.build_V_from_certs(channels, imp01, certs, n_users, seed, args.temp,
                                          shuffle=True, activity=activity)

        res = {}
        for name, V in [("BPR", None), ("real", V_real), ("shuf", V_shuf)]:
            m = S2.train_mf(n_users, n_items_mf, imp01_mf, V, args.epochs,
                            args.lam if V is not None else 0.0, seed)
            ev = S2.evaluate(m, imp_eval_mf, n_items_mf, seed)
            res[name] = ev["pair_acc"]
        adv_real = res["real"] - res["BPR"]; adv_shuf = res["shuf"] - res["BPR"]
        grid[alpha] = dict(cap_auroc=cap_auroc, mean_d_tag=mean_d_tag, mean_d_music=mean_d_music,
                           bpr=res["BPR"], real=res["real"], shuf=res["shuf"],
                           adv_real=adv_real, adv_shuf=adv_shuf)
        log(f"[alpha={alpha}] captureAUROC={cap_auroc:.3f} (d_tag={mean_d_tag:+.4f} d_music={mean_d_music:+.4f}) | "
            f"implantEnv2 pairAcc BPR={res['BPR']:.4f} real={res['real']:.4f} shuf={res['shuf']:.4f} | "
            f"adv_real={adv_real:+.4f} adv_shuf={adv_shuf:+.4f}")

    a1 = max(alphas)
    g = grid[a1]
    method_ok = (g["cap_auroc"] > 0.55 and g["adv_real"] > 0 and
                 g["adv_real"] > 1.3 * max(g["adv_shuf"], 0))
    verdict = "METHOD_OK" if method_ok else "METHOD_FAIL"
    log(f"[verdict@alpha={a1}] captureAUROC={g['cap_auroc']:.3f} adv_real={g['adv_real']:+.4f} "
        f"adv_shuf={g['adv_shuf']:+.4f} => {verdict}")
    log("METHOD_OK => today's negative is a DATA problem (switch datasets); "
        "METHOD_FAIL => the estimator can't exploit user-specific certs (fix method or change topic).")
    json.dump({"args": vars(args), "grid": grid, "verdict": verdict},
              open(os.path.join(WORK, f"stage4_seed{seed}.json"), "w"), indent=2)
    log("saved stage4_seed%d.json" % seed)


if __name__ == "__main__":
    main()
