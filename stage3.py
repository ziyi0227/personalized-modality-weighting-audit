#!/usr/bin/env python3
"""CrossFit-Disagree Stage-3: correlated-noise grid & the pi=1 failure boundary.

The decisive prediction of the method (card M3): the cross-environment
certificate can only unmask noise that is NOT perfectly persistent across
environments. So injected content+behavior noise (rho=1, same cells) that
appears in only 1 or 2 of the 3 time-environments should be detected (the
noised modality's certificate drops for polluted users; contamination AUROC
> 0.5) and the tournament should recover clean ranking better than BPR. When
the SAME noise is present in all 3 environments (pi=1) it becomes
observationally indistinguishable from true signal: certificate does not drop
(AUROC -> 0.5) and the real-cert advantage over BPR must vanish.

We fix rho=1 (content & behavior noise share the same user cells -- the regime
the method targets) and sweep pi in {0, 0.5, 1} (noise persists in 1, 2, 3
envs). Noised modality = the clean global-best modality (most to lose).

Noise model (pair level, mirrors stage1.apply_noise):
  * content: for a polluted pair, the noised modality's item features are
    swapped to a RANDOM unmatched video (severs the modality-preference link).
  * behavior: the pair's preference direction is flipped (wrong label).
Both hit exactly the same (user, env) cells (rho=1).

Evaluation is always on the ORIGINAL clean env2 pairs (unpolluted ground truth).

Usage:
  python stage3.py --seed 0 [--noise-mod tag] [--frac 0.5] [--epochs 20 --lam 1.0 --temp 0.1]
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import stage1 as S1
import stage2 as S2

WORK = os.environ.get("CF_WORK", "./work")
DEV = S2.DEV


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def make_pollution(n_users, pairs, frac, pi, seed):
    """Choose polluted users and, per user, the set of envs the noise persists in.
    pi -> number of noised envs per polluted user: 1 + round(2*pi) in {1,2,3}."""
    rng = np.random.RandomState(5000 + seed)
    noisy = rng.choice(n_users, int(n_users * frac), replace=False)
    n_env = int(round(1 + 2 * pi))                      # 1, 2, or 3
    noised = {}                                         # user -> set(envs)
    for u in noisy:
        envs = rng.choice(3, n_env, replace=False)
        noised[u] = set(envs.tolist())
    return set(noisy.tolist()), noised


def pollute_modality_pairs(pairs, noised, rand_map, content=True, behavior=True):
    """Return per-env polluted pairs for ONE modality. content=True swaps that
    modality's vrows to a random video for polluted cells; behavior=True flips
    the preference direction. A pair is polluted if its user has this env noised."""
    out = {}
    for e in range(3):
        P = pairs[e].copy()
        if len(P) == 0:
            out[e] = P; continue
        mask = np.array([P[k, 0] in noised and e in noised[P[k, 0]] for k in range(len(P))])
        vi, vj = P[:, 1].copy(), P[:, 2].copy()
        if content and mask.any():
            vi[mask] = rand_map[vi[mask]]
            vj[mask] = rand_map[vj[mask]]
        if behavior and mask.any():
            # flip preferred/less-preferred for polluted pairs
            vi[mask], vj[mask] = vj[mask].copy(), vi[mask].copy()
        out[e] = np.stack([P[:, 0], vi, vj], axis=1)
    return out


def certs_with_noise(channels, pairs, noised_mod, noised, rand_map, n_users, fz, seed):
    """M1 certs where ONLY noised_mod gets content+behavior noise; other
    modalities get behavior noise only (rho=1: same cells, but content is
    modality-specific). Returns dict channel->Series and the noised-mod per-user
    cert plus polluted-user membership for AUROC."""
    base_rows = np.unique(np.concatenate([pairs[e][:, 1:3].ravel() for e in range(3) if len(pairs[e])]))
    # content noise can swap a paired video to rand_map[row]; donors must cover both
    needed = np.unique(np.concatenate([base_rows, rand_map[base_rows]]))
    donors, _ = S1.build_donor_map(fz["first_tag"], fz["ddec"], fz["pdec"], seed, needed=needed)
    results = {}
    for ch, F in channels.items():
        is_noised = (ch == noised_mod)
        pj = pollute_modality_pairs(pairs, noised, rand_map,
                                    content=is_noised, behavior=True)
        per_fold = {}
        for held in range(3):
            tr = np.concatenate([pj[e] for e in range(3) if e != held])
            he = pj[held]
            m = S1.train_probe(n_users, F, tr, seed * 10 + held)
            base = S1.pair_losses(m, F, he)
            deltas = np.zeros(len(he))
            for d in range(S1.N_DONORS):
                deltas += S1.pair_losses(m, F, he, swap_map=torch.from_numpy(donors[:, d])) - base
            deltas /= S1.N_DONORS
            per_fold[held] = pd.DataFrame({"u": he[:, 0], "d": deltas}).groupby("u")["d"].mean()
        allu = sorted(set().union(*[set(s.index) for s in per_fold.values()]))
        M = np.full((len(allu), 3), np.nan)
        uix = {u: i for i, u in enumerate(allu)}
        for f, s in per_fold.items():
            M[[uix[u] for u in s.index], f] = s.values
        nf = (~np.isnan(M)).sum(1)
        mu = np.nanmean(M, axis=1)
        se = np.where(nf > 1, np.nanstd(M, axis=1, ddof=1) / np.sqrt(nf), np.nan)
        r = np.where(nf > 1, mu - S1.GAMMA * np.nan_to_num(se), mu)
        results[ch] = pd.Series(r, index=allu)
    return results


def auroc(labels, scores):
    """AUROC that low score => positive (contaminated). Rank-based."""
    labels = np.asarray(labels); scores = np.asarray(-scores)   # low cert = contaminated
    order = np.argsort(scores)
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    npos = labels.sum(); nneg = len(labels) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def build_V_from_certs(channels, pairs01_poll, certs, n_users, seed, temp,
                       shuffle=False, activity=None):
    """Signed tournament margin from (possibly shuffled) certs, probes trained on
    the polluted train pairs (behavior noise present)."""
    cmat = np.zeros((n_users, len(channels)))
    for mi, ch in enumerate(channels):
        s = certs[ch]; cmat[s.index.values, mi] = s.values
    if shuffle:
        rng = np.random.RandomState(777 + seed)
        for mi in range(cmat.shape[1]):
            col = cmat[:, mi].copy()
            for dec in np.unique(activity):
                idx = np.where(activity == dec)[0]
                col[idx] = col[rng.permutation(idx)]
            cmat[:, mi] = col
    rpos = np.clip(cmat, 0, None)
    u = pairs01_poll[:, 0]
    votes = np.zeros((len(pairs01_poll), len(channels)))
    for mi, (ch, F) in enumerate(channels.items()):
        probe = S1.train_probe(n_users, F, pairs01_poll, seed * 20 + mi)
        votes[:, mi] = np.tanh(S2.probe_score_diff(probe, F, u, pairs01_poll[:, 1], pairs01_poll[:, 2]) / temp)
    w = rpos[u]; denom = w.sum(1)
    V = np.where(denom > 0, (w * votes).sum(1) / np.where(denom > 0, denom, 1), 0.0)
    return V.astype(np.float32), cmat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-mod", default=None)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=0.1)
    args = ap.parse_args()
    seed = args.seed
    np.random.seed(seed); torch.manual_seed(seed)

    meta = json.load(open(os.path.join(WORK, "meta.json")))
    fz = np.load(os.path.join(WORK, "features.npz"))
    df = pd.read_parquet(os.path.join(WORK, "log.parquet"))
    channels = {"tag": fz["F_tag"], "music": fz["F_music"], "meta": fz["F_meta"]}
    n_users, n_items = meta["n_users"], meta["n_videos"]
    chan_list = list(channels)

    pairs = S1.build_pairs(df)                          # clean ground-truth pairs
    clean01 = np.concatenate([pairs[0], pairs[1]])
    clean_eval = pairs[2]
    rand_map = np.random.RandomState(2000 + seed).permutation(fz["F_tag"].shape[0])

    # compact item space for MF only (see stage2): full n_videos is 25.3M but only
    # ~2.9M items appear in pairs. behavior-noise keeps original ids, so poll01's
    # items are a subset of the clean pair items; this covers all pi.
    mf_items = np.unique(np.concatenate([pairs[e][:, 1:3].ravel() for e in range(3) if len(pairs[e])]))
    n_items_mf = len(mf_items)

    def _remap(P):
        Q = P.copy()
        Q[:, 1] = np.searchsorted(mf_items, P[:, 1])
        Q[:, 2] = np.searchsorted(mf_items, P[:, 2])
        return Q
    clean_eval_mf = _remap(clean_eval)
    log(f"MF compact items: {n_items_mf:,} (of {n_items:,} total videos)")

    # global-best modality on CLEAN data (default noised modality)
    clean_certs = S2.compute_certs(channels, pairs, n_users, fz, seed)
    glob_best = max(channels, key=lambda c: clean_certs[c].mean())
    noised_mod = args.noise_mod or glob_best
    log(f"noised modality = {noised_mod} (clean global-best = {glob_best})")

    pc = pd.Series(clean01[:, 0]).value_counts()
    activity = np.zeros(n_users, dtype=int)
    if len(pc) > 10:
        activity[pc.index.values] = pd.qcut(pc.rank(method="first"), 10, labels=False).values

    grid = {}
    for pi in [0.0, 0.5, 1.0]:
        noisy_set, noised = make_pollution(n_users, pairs, args.frac, pi, seed)
        # polluted train pairs (behavior flip on polluted cells; content is per-modality
        # so the recommender -- which has no modality features -- only sees behavior flip)
        beh = pollute_modality_pairs(pairs, noised, rand_map, content=False, behavior=True)
        poll01 = np.concatenate([beh[0], beh[1]])
        poll01_mf = _remap(poll01)

        certs = certs_with_noise(channels, pairs, noised_mod, noised, rand_map, n_users, fz, seed)
        # contamination AUROC: does low cert of the noised modality flag polluted users?
        s = certs[noised_mod]
        lab = np.array([1 if u in noisy_set else 0 for u in s.index])
        cert_drop = s[[u for u in s.index if u in noisy_set]].mean() - s[[u for u in s.index if u not in noisy_set]].mean()
        au = auroc(lab, s.values)

        V_real, cmat = build_V_from_certs(channels, poll01, certs, n_users, seed, args.temp)
        V_shuf, _ = build_V_from_certs(channels, poll01, certs, n_users, seed, args.temp,
                                       shuffle=True, activity=activity)

        res = {}
        for name, V in [("BPR", None), ("real", V_real), ("shuf", V_shuf)]:
            m = S2.train_mf(n_users, n_items_mf, poll01_mf, V, args.epochs,
                            args.lam if V is not None else 0.0, seed)
            ev = S2.evaluate(m, clean_eval_mf, n_items_mf, seed)     # eval on CLEAN env2
            res[name] = ev["pair_acc"]
        adv_real = res["real"] - res["BPR"]
        adv_shuf = res["shuf"] - res["BPR"]
        grid[pi] = dict(cert_drop=float(cert_drop), auroc=au,
                        bpr=res["BPR"], real=res["real"], shuf=res["shuf"],
                        adv_real=adv_real, adv_shuf=adv_shuf)
        log(f"[pi={pi}] certDrop(noised {noised_mod})={cert_drop:+.4f} AUROC={au:.3f} | "
            f"cleanEnv2 pairAcc BPR={res['BPR']:.4f} real={res['real']:.4f} shuf={res['shuf']:.4f} | "
            f"adv_real={adv_real:+.4f} adv_shuf={adv_shuf:+.4f}")

    # boundary verdict: advantage should be positive at pi=0 and collapse at pi=1
    a0, a1 = grid[0.0]["adv_real"], grid[1.0]["adv_real"]
    au0, au1 = grid[0.0]["auroc"], grid[1.0]["auroc"]
    verdict = "PASS" if (a0 > 0 and a1 <= 0.5 * a0 and au0 > 0.5 >= au1 - 0.02) else "CHECK"
    log(f"[boundary] adv_real pi0={a0:+.4f} -> pi1={a1:+.4f}; AUROC pi0={au0:.3f} -> pi1={au1:.3f} => {verdict}")
    json.dump({"args": vars(args), "noised_mod": noised_mod, "grid": grid, "verdict": verdict},
              open(os.path.join(WORK, f"stage3_seed{seed}.json"), "w"), indent=2)
    log("saved stage3_seed%d.json" % seed)


if __name__ == "__main__":
    main()
