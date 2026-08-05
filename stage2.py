#!/usr/bin/env python3
"""CrossFit-Disagree Stage-2: full M2 tournament recommender + M3 negative controls.

Builds on stage1.py (M1 certificates). Pipeline:
  1. Reuse stage1 machinery to build session pairs and per-user-modality
     certificates r_{u,m} (cross-fitted, matched-permutation LCB).
  2. M2: train a base MF recommender with BPR on env0+env1, then add the
     positive-reliability-weighted SIGNED tournament loss (eq. 2-4 of the card):
        v_{u,m,i,j} = tanh((s_m(u,i)-s_m(u,j))/T)         # frozen probe votes
        V_{u,i,j}   = sum_m [r_{u,m}]_+ v / sum_m [r_{u,m}]_+   (0 if no pos cert)
        L = L_BPR + lambda*|V|*softplus(-sign(V)*(s_ui - s_uj))
     Certificates and probe votes are STOP-GRADIENT (fixed targets).
  3. Evaluate on the held-out env2: pairwise ranking accuracy + NDCG@20/Recall@20
     against sampled negatives.
  4. M3 decisive negative control: reshuffle r_{u,m} across same-activity-decile
     users (breaks user correspondence, keeps marginal). If the real-cert gain
     over BPR survives shuffling, the user-specific-certificate claim is refuted.
     Also reports the gain restricted to "conflict" users (user-top modality !=
     global-top modality).

Usage:
  python stage2.py --seed 0 [--epochs 15] [--lam 0.5] [--temp 0.1]
Requires stage1 prep outputs in $CF_WORK (features.npz, log.parquet, meta.json).
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import stage1 as S1

WORK = os.environ.get("CF_WORK", "./work")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MFDIM = 64
N_NEG_EVAL = 99
K = 20


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


class MF(nn.Module):
    def __init__(self, n_users, n_items, d=MFDIM):
        super().__init__()
        self.pu = nn.Embedding(n_users, d)
        self.qv = nn.Embedding(n_items, d)
        self.bv = nn.Embedding(n_items, 1)
        nn.init.normal_(self.pu.weight, std=0.01)
        nn.init.normal_(self.qv.weight, std=0.01)
        nn.init.zeros_(self.bv.weight)

    def score(self, u, v):
        return (self.pu(u) * self.qv(v)).sum(1) + self.bv(v).squeeze(1)


@torch.no_grad()
def probe_score_diff(model, F, u, vi, vj):
    """Frozen probe: s_m(u,i)-s_m(u,j)."""
    Ft = torch.from_numpy(F).to(DEV)
    ut = torch.from_numpy(u).to(DEV)
    return (model(ut, Ft[vi]) - model(ut, Ft[vj])).cpu().numpy()


def compute_certs(channels, pairs, n_users, fz, seed):
    """M1: per-user-modality certificate via cross-fitted matched permutation."""
    needed = np.unique(np.concatenate([pairs[e][:, 1:3].ravel() for e in range(3) if len(pairs[e])]))
    donors, lvl = S1.build_donor_map(fz["first_tag"], fz["ddec"], fz["pdec"], seed, needed=needed)
    results = {}
    for ch, F in channels.items():
        per_fold = {}
        for held in range(3):
            tr = np.concatenate([pairs[e] for e in range(3) if e != held])
            he = pairs[held]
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


def build_V(channels, pairs01, certs, n_users, seed, temp, shuffle=False, activity=None):
    """Precompute the signed tournament margin V for each training pair.
    Probes trained on env0+env1 (same as recommender training data)."""
    cert_mat = np.zeros((n_users, len(channels)))       # r_{u,m}, clamped later
    for mi, ch in enumerate(channels):
        s = certs[ch]
        cert_mat[s.index.values, mi] = s.values
    if shuffle:
        # reshuffle each modality's certs across same-activity-decile users
        rng = np.random.RandomState(777 + seed)
        for mi in range(cert_mat.shape[1]):
            col = cert_mat[:, mi].copy()
            for dec in np.unique(activity):
                idx = np.where(activity == dec)[0]
                col[idx] = col[rng.permutation(idx)]
            cert_mat[:, mi] = col
    rpos = np.clip(cert_mat, 0, None)                   # [r]_+

    u = pairs01[:, 0]
    votes = np.zeros((len(pairs01), len(channels)))
    for mi, (ch, F) in enumerate(channels.items()):
        probe = S1.train_probe(n_users, F, pairs01, seed * 20 + mi)
        d = probe_score_diff(probe, F, u, pairs01[:, 1], pairs01[:, 2])
        votes[:, mi] = np.tanh(d / temp)
    w = rpos[u]                                          # per-pair modality weights
    denom = w.sum(1)
    V = np.where(denom > 0, (w * votes).sum(1) / np.where(denom > 0, denom, 1), 0.0)
    return V.astype(np.float32), cert_mat


def train_mf(n_users, n_items, pairs01, V, epochs, lam, seed):
    torch.manual_seed(seed)
    model = MF(n_users, n_items).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-6)
    P = torch.from_numpy(pairs01).to(DEV)
    Vt = torch.from_numpy(V).to(DEV) if V is not None else None
    B = 8192
    for ep in range(epochs):
        perm = torch.randperm(len(P), device=DEV)
        for i in range(0, len(P), B):
            idx = perm[i:i + B]
            b = P[idx]
            u, vi, vj = b[:, 0], b[:, 1], b[:, 2]
            diff = model.score(u, vi) - model.score(u, vj)
            loss = nn.functional.softplus(-diff).mean()
            if Vt is not None and lam > 0:
                v = Vt[idx]
                sgn = torch.sign(v)
                tourn = (v.abs() * nn.functional.softplus(-sgn * diff)).mean()
                loss = loss + lam * tourn
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


@torch.no_grad()
def evaluate(model, pairs2, n_items, seed):
    """Held-out env2: pairwise ranking accuracy + NDCG@20 / Recall@20 vs sampled negs."""
    P = torch.from_numpy(pairs2).to(DEV)
    u, vi, vj = P[:, 0], P[:, 1], P[:, 2]
    acc_pair = (model.score(u, vi) > model.score(u, vj)).float().cpu().numpy()
    # listwise: positive = preferred item vi, rank among N_NEG_EVAL sampled negatives
    rng = np.random.RandomState(seed)
    ndcg, recall = [], []
    uarr, parr = pairs2[:, 0], pairs2[:, 1]
    negs = rng.randint(0, n_items, size=(len(pairs2), N_NEG_EVAL))
    negs_t = torch.from_numpy(negs).to(DEV)
    ut = torch.from_numpy(uarr).to(DEV)
    pt = torch.from_numpy(parr).to(DEV)
    B = 4096
    for i in range(0, len(pairs2), B):
        uu = ut[i:i + B]; pp = pt[i:i + B]; nn_ = negs_t[i:i + B]
        ps = model.score(uu, pp).unsqueeze(1)                       # (b,1)
        ns = (model.pu(uu).unsqueeze(1) * model.qv(nn_)).sum(2) + model.bv(nn_).squeeze(2)  # (b,neg)
        rank = (ns > ps).sum(1).cpu().numpy()                       # #negs above positive
        for rk in rank:
            hit = rk < K
            recall.append(1.0 if hit else 0.0)
            ndcg.append(1.0 / np.log2(rk + 2) if hit else 0.0)
    return dict(pair_acc=float(acc_pair.mean()),
                ndcg=float(np.mean(ndcg)), recall=float(np.mean(recall)),
                acc_by_user=pd.DataFrame({"u": pairs2[:, 0], "a": acc_pair}).groupby("u")["a"].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=0.1)
    args = ap.parse_args()
    seed = args.seed
    np.random.seed(seed); torch.manual_seed(seed)

    meta = json.load(open(os.path.join(WORK, "meta.json")))
    fz = np.load(os.path.join(WORK, "features.npz"))
    df = pd.read_parquet(os.path.join(WORK, "log.parquet"))
    channels = {"tag": fz["F_tag"], "music": fz["F_music"], "meta": fz["F_meta"]}
    n_users, n_items = meta["n_users"], meta["n_videos"]

    log("building session pairs...")
    pairs = S1.build_pairs(df)
    pairs01 = np.concatenate([pairs[0], pairs[1]])
    pairs2 = pairs[2]
    log(f"train pairs {len(pairs01):,}, test(env2) pairs {len(pairs2):,}")

    # compact item space for the MF recommender only: n_videos is 25.3M but only
    # ~2.9M items ever appear in pairs. Full embeddings would need ~20GB; remap to
    # the observed items so MF fits in ~2-3GB. Probes keep the ORIGINAL ids (they
    # index the F feature matrices), so build_V is unaffected.
    mf_items = np.unique(np.concatenate([pairs01[:, 1:3].ravel(), pairs2[:, 1:3].ravel()]))
    n_items_mf = len(mf_items)

    def _remap(P):
        Q = P.copy()
        Q[:, 1] = np.searchsorted(mf_items, P[:, 1])
        Q[:, 2] = np.searchsorted(mf_items, P[:, 2])
        return Q
    pairs01_mf = _remap(pairs01)
    pairs2_mf = _remap(pairs2)
    log(f"MF compact items: {n_items_mf:,} (of {n_items:,} total videos)")

    # activity decile per user (by #pairs in train) for the shuffle control
    pc = pd.Series(pairs01[:, 0]).value_counts()
    activity = np.zeros(n_users, dtype=int)
    if len(pc) > 10:
        adec = pd.qcut(pc.rank(method="first"), 10, labels=False)
        activity[pc.index.values] = adec.values

    log("computing M1 certificates (cross-fitted)...")
    certs = compute_certs(channels, pairs, n_users, fz, seed)
    glob_best = max(channels, key=lambda c: certs[c].mean())
    log("global-best modality:", glob_best,
        {c: round(float(certs[c].mean()), 4) for c in channels})

    log("precomputing tournament margins V (real & shuffled certs)...")
    V_real, cert_mat = build_V(channels, pairs01, certs, n_users, seed, args.temp)
    V_shuf, _ = build_V(channels, pairs01, certs, n_users, seed, args.temp,
                        shuffle=True, activity=activity)
    log(f"V_real: nonzero {np.mean(V_real != 0):.2%}, mean|V| {np.abs(V_real).mean():.3f}")

    # conflict users: per-user top cert modality != global best
    top_mod = np.full(n_users, -1)
    cm = cert_mat.copy()
    has = cm.max(1) > -1e9
    top_mod[has] = cm[has].argmax(1)
    gb_idx = list(channels).index(glob_best)
    conflict_users = set(np.where((top_mod >= 0) & (top_mod != gb_idx))[0].tolist())

    results = {}
    for name, V in [("BPR", None), ("real-cert", V_real), ("shuffled-cert", V_shuf)]:
        m = train_mf(n_users, n_items_mf, pairs01_mf, V, args.epochs, args.lam if V is not None else 0.0, seed)
        ev = evaluate(m, pairs2_mf, n_items_mf, seed)
        cu = [u for u in ev["acc_by_user"].index if u in conflict_users]
        conf_acc = float(ev["acc_by_user"].loc[cu].mean()) if cu else float("nan")
        results[name] = dict(pair_acc=ev["pair_acc"], ndcg=ev["ndcg"], recall=ev["recall"],
                             conflict_pair_acc=conf_acc, n_conflict=len(cu))
        log(f"[{name}] pairAcc={ev['pair_acc']:.4f} NDCG@20={ev['ndcg']:.4f} "
            f"Recall@20={ev['recall']:.4f} | conflict-user pairAcc={conf_acc:.4f} (n={len(cu)})")

    # verdict: faithful metric is pairwise accuracy on held-out EXPOSURE pairs
    # (random-negative NDCG reintroduces the exposure bias KuaiRand avoids), and
    # the mechanism's target group is conflict users (user-top modality != global).
    def gains(metric):
        b = results["BPR"][metric]
        return results["real-cert"][metric] - b, results["shuffled-cert"][metric] - b
    g_real, g_shuf = gains("pair_acc")
    gc_real, gc_shuf = gains("conflict_pair_acc")
    verdict = "PASS" if gc_real > 0 and gc_real > 1.3 * max(gc_shuf, 0) else "CHECK"
    log(f"[M3-shuffle] pairAcc gain all: real={g_real:+.4f} shuf={g_shuf:+.4f} | "
        f"conflict: real={gc_real:+.4f} shuf={gc_shuf:+.4f} -> mechanism {verdict}")
    json.dump({"args": vars(args), "global_best": glob_best, "results": results,
               "pairacc_gain_real": g_real, "pairacc_gain_shuffled": g_shuf,
               "conflict_gain_real": gc_real, "conflict_gain_shuffled": gc_shuf,
               "verdict": verdict},
              open(os.path.join(WORK, f"stage2_seed{seed}.json"), "w"), indent=2)
    log("saved stage2_seed%d.json" % seed)


if __name__ == "__main__":
    main()
