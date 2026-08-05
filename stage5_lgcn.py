#!/usr/bin/env python3
"""stage5_lgcn.py - LightGCN backbone audit (P0-1 robustness check).
Usage: CF_WORK=./work_tsv python stage5_lgcn.py --seed 0 --heads BPR,GM,ATT,MWN
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import stage1 as S1
import stage5 as S5

WORK = os.environ.get("CF_WORK", "./work")
DEV  = "cuda" if torch.cuda.is_available() else "cpu"
MFDIM = 64

def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)

def build_adj(pairs01, n_users, n_items):
    u = torch.from_numpy(pairs01[:, 0]).long()
    v = torch.from_numpy(pairs01[:, 1]).long() + n_users
    N = n_users + n_items
    deg = torch.zeros(N)
    deg.scatter_add_(0, u, torch.ones(len(u)))
    deg.scatter_add_(0, v, torch.ones(len(v)))
    deg.scatter_add_(0, v, torch.ones(len(v)))
    deg.scatter_add_(0, u, torch.ones(len(u)))
    deg = deg.clamp(min=1).pow(-0.5)
    rows = torch.cat([u, v])
    cols = torch.cat([v, u])
    vals = deg[rows] * deg[cols]
    return torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (N, N)).to(DEV)


class LGCNMF(nn.Module):
    def __init__(self, n_users, n_items, feat, adj, mode="gm", user_perm=None):
        super().__init__()
        self.mode = mode
        self.n_users = n_users
        self.n_items = n_items
        self.mods = list(feat.keys())
        M = len(self.mods)
        d = MFDIM
        self.pu0 = nn.Embedding(n_users, d)
        self.qi0 = nn.Embedding(n_items, d)
        self.bv  = nn.Embedding(n_items, 1)
        nn.init.normal_(self.pu0.weight, std=0.01)
        nn.init.normal_(self.qi0.weight, std=0.01)
        nn.init.zeros_(self.bv.weight)
        self.adj = adj
        self.proj  = nn.ModuleDict({m: nn.Linear(feat[m].shape[1], d, bias=False) for m in self.mods})
        self.gproj = nn.ModuleDict({m: nn.Linear(d, d, bias=False) for m in self.mods})
        self._feat = feat
        self.scale = nn.Parameter(torch.tensor(1.0))
        if mode == "gm":
            self.alpha = nn.Parameter(torch.zeros(M))
        elif mode == "att":
            self.att_q = nn.Linear(d, d, bias=False)
            self.att_k = nn.Parameter(torch.zeros(M, d))
        elif mode == "mwn":
            self.mwn = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, M))
            nn.init.zeros_(self.mwn[2].weight)
            nn.init.zeros_(self.mwn[2].bias)
        if user_perm is not None:
            self.register_buffer("user_perm", user_perm)
        else:
            self.user_perm = None

    def _prop(self):
        E0 = torch.cat([self.pu0.weight, self.qi0.weight], dim=0)
        E1 = torch.sparse.mm(self.adj, E0)
        E2 = torch.sparse.mm(self.adj, E1)
        E  = (E0 + E1 + E2) / 3.0
        return E[:self.n_users], E[self.n_users:]

    def _alpha(self, u):
        ui = self.user_perm[u] if self.user_perm is not None else u
        pu, _ = self._prop()
        if self.mode == "gm":
            return torch.softmax(self.alpha, 0).unsqueeze(0).expand(u.shape[0], -1)
        elif self.mode == "att":
            q = self.att_q(pu[ui])
            return torch.softmax(q @ self.att_k.t() / (q.shape[1] ** 0.5), dim=1)
        elif self.mode == "mwn":
            return torch.softmax(self.mwn(pu[ui]), dim=1)

    def score(self, u, it):
        pu, qi = self._prop()
        base = self.bv(it).squeeze(1) + (pu[u] * qi[it]).sum(1)
        if self.mode == "bpr":
            return base
        a   = self._alpha(u)
        dev = pu.device
        mod = torch.zeros(u.shape[0], device=dev)
        for k, m in enumerate(self.mods):
            fm  = self._feat[m]
            idx = it if it.device == fm.device else it.to(fm.device)
            e_m = F.normalize(self.proj[m](fm[idx].to(dev)), dim=1)
            g_m = F.normalize(self.gproj[m](pu[u]), dim=1)
            mod = mod + a[:, k] * (g_m * e_m).sum(1)
        return base + self.scale * mod


def train_lgcn(model, pairs01, epochs, seed, lr=1e-2, wd=1e-6, B=8192):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    P = torch.from_numpy(pairs01).to(DEV)
    for ep in range(epochs):
        perm = torch.randperm(len(P), device=DEV)
        for i in range(0, len(P), B):
            b = P[perm[i:i+B]]
            u, vi, vj = b[:, 0], b[:, 1], b[:, 2]
            loss = F.softplus(-(model.score(u, vi) - model.score(u, vj))).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed",   type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--heads",  default="BPR,GM,ATT,MWN")
    ap.add_argument("--n_perm", type=int, default=5)
    args = ap.parse_args()
    seed  = args.seed
    heads = [h for h in args.heads.split(",") if h]
    np.random.seed(seed)
    torch.manual_seed(seed)

    meta = json.load(open(os.path.join(WORK, "meta.json")))
    fz   = np.load(os.path.join(WORK, "features.npz"))
    df   = pd.read_parquet(os.path.join(WORK, "log.parquet"))
    if "modalities" in meta:
        channels = {m: fz[m] for m in meta["modalities"]}
    else:
        channels = {"tag": fz["F_tag"], "music": fz["F_music"], "meta": fz["F_meta"]}
    n_users  = meta["n_users"]

    log("building pairs...")
    if "urow" in df.columns:
        pairs = S1.build_pairs(df)
    else:
        pairs = S5.build_pairs_binary(df, seed=seed)

    pairs01 = np.concatenate([pairs[0], pairs[1]])
    pairs2  = pairs[2]
    log(f"train {len(pairs01):,}  test {len(pairs2):,}")

    mf_items = np.unique(np.concatenate([pairs01[:, 1:3].ravel(), pairs2[:, 1:3].ravel()]))
    n_items  = len(mf_items)

    def remap(P):
        Q = P.copy()
        Q[:, 1] = np.searchsorted(mf_items, P[:, 1])
        Q[:, 2] = np.searchsorted(mf_items, P[:, 2])
        return Q

    p01, p2 = remap(pairs01), remap(pairs2)
    log(f"LightGCN items: {n_items:,}")

    feat = {m: torch.from_numpy(channels[m][mf_items].astype(np.float32)).to(DEV) for m in channels}
    adj  = build_adj(p01, n_users, n_items)

    pc = pd.Series(pairs01[:, 0]).value_counts()
    activity = np.zeros(n_users, dtype=int)
    if len(pc) > 10:
        activity[pc.index.values] = pd.qcut(pc.rank(method="first"), 10, labels=False).values

    rng = np.random.RandomState(777 + seed)
    perm_draws = []
    for _ in range(args.n_perm):
        perm = np.arange(n_users)
        for dec in np.unique(activity):
            idx = np.where(activity == dec)[0]
            perm[idx] = idx[rng.permutation(len(idx))]
        perm_draws.append(torch.from_numpy(perm).long().to(DEV))

    seen = np.zeros(n_users, dtype=bool)
    seen[pd.unique(pairs01[:, 0])] = True

    MODE = {"BPR": "bpr", "GM": "gm", "ATT": "att", "MWN": "mwn"}
    metrics, contrasts, glob_info = {}, {}, {}

    for H in heads:
        m = LGCNMF(n_users, n_items, feat, adj, mode=MODE[H]).to(DEV)
        m = train_lgcn(m, p01, args.epochs, seed)
        ev = S5.evaluate(m, p2, n_items, seed, None, activity)
        key = H if H in ("BPR", "GM") else f"{H}-real"
        metrics[key] = {k: ev[k] for k in S5.METRIC_KEYS}
        log(f"[{H}] pairAcc={ev['pair_acc']:.4f} NDCG={ev['ndcg']:.4f} Recall={ev['recall']:.4f}")

        if H not in ("BPR", "GM"):
            with torch.no_grad():
                a_all = m._alpha(torch.arange(n_users, device=DEV)).cpu().numpy()
            glob_info[H] = {"global_weights": a_all[seen].mean(0).tolist()}
            sh = S5.shuf_eval(m, perm_draws, p2, n_items, seed, None, activity)
            metrics[f"{H}-shuf"] = {k: sh[k] for k in S5.METRIC_KEYS}
            metrics[f"{H}-shuf"]["_pair_acc_std"] = sh["_pair_acc_std"]
            if "GM" in metrics:
                contrasts[f"{H}_minus_GM"] = (metrics[f"{H}-real"]["pair_acc"]
                                              - metrics["GM"]["pair_acc"])
            contrasts[f"{H}real_minus_{H}shuf"] = (metrics[f"{H}-real"]["pair_acc"]
                                                   - metrics[f"{H}-shuf"]["pair_acc"])
            log(f"[{H}-shuf] pairAcc={sh['pair_acc']:.4f}")

    if "BPR" in metrics and "GM" in metrics:
        contrasts["GM_minus_BPR"] = metrics["GM"]["pair_acc"] - metrics["BPR"]["pair_acc"]
    log("[LGCN AUDIT]", {k: round(v, 4) for k, v in contrasts.items()})

    out = dict(args=vars(args), backbone="LightGCN2", heads=heads,
               metrics=metrics, contrasts=contrasts, glob_info=glob_info)
    fname = os.path.join(WORK, f"stage5_lgcn_seed{seed}.json")
    json.dump(out, open(fname, "w"), indent=2)
    log(f"saved {fname}")
    print(f"LGCN_SEED{seed}_DONE")


if __name__ == "__main__":
    main()
