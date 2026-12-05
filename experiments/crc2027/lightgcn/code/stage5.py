#!/usr/bin/env python3
"""CrossFit-Disagree Stage-5: AUDIT of the "user-level modality weighting" claim.

This is NOT our certificate method. It faithfully reduces onto ONE shared
collaborative MF backbone (p_u . q_i + b_i) the family of per-user modality-
weighting mechanisms that M3CSR (RecSys'24, Kuaishou), attention gates, Meta-
weight nets, GUIDER, etc. claim as their contribution -- and subjects EACH of
them to the decisive control those papers never ran: a within-activity-decile
shuffle of the user<->weight binding, applied at EVAL time only.

Arms share the same backbone; they differ ONLY in the modality-weighting head:

  BPR      s = p_u.q_i + b_i                                  (no-modality floor)
  GM       s += scale * sum_m  alpha_m       * cos(g_m(p_u), e_m(i))   (GLOBAL weight)
  <H>-real s += scale * sum_m  alpha^H_{u,m} * cos(g_m(p_u), e_m(i))   (per-user weight)
  <H>-shuf same as <H>-real but the weight head is queried with a within-decile
           PERMUTED user identity pi(u); the base score, q_i, and both modality
           projections stay indexed by the TRUE u, so ONLY the weight<->user
           binding is scrambled.

Per-user heads H audited (all start at a uniform softmax == GM, so <H>-real - GM
is the pure value of making the weight per-user):
  PUM     free per-user weight table         (M3CSR user-modality-strength; max capacity)
  ATT     per-user attention over modalities (bilinear gate, query = f(p_u))
  MWN     hypernetwork MLP(p_u) -> weights   (Meta-weight-net family)
  GUIDER  low-rank per-user weight table     (regularized/guided capacity)

Decisive per head (paired t across seeds in stage5_agg):
  <H>-real - GM        = value of making the weight per-user (raw capacity incl. overfit)
  <H>real - <H>shuf    = value of the CORRECT per-user binding = TRUE personalization,
                         capacity held fixed. ~0 => the "personalization" is fake.

CRITICAL: the shuffle is NEVER applied at train time. A permutation is a bijection;
training a per-user head with a permuted index just relabels which slot learns which
user's optimum -- the scramble is fully absorbed and -shuf converges bit-identical to
-real. We FREEZE -real and permute the weight<->user binding only at eval (mirrors
stage2's post-hoc certificate shuffle), averaging N_PERM draws for variance reduction.

Usage:
  CF_WORK=./work_tsv python stage5.py --seed 0 [--epochs 15] [--implant 0.5]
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
GD_RANK = 8
HEADS = ["PUM", "ATT", "MWN", "GUIDER"]                 # per-user weight mechanisms
MODE = {"BPR": "bpr", "GM": "gm", "GMc": "gmc", "PUM": "pum", "ATT": "att",
        "MWN": "mwn", "GUIDER": "guider", "ATTd": "attd", "MWNd": "mwnd"}
PER_USER_MODES = ("pum", "att", "mwn", "guider", "attd", "mwnd")
METRIC_KEYS = ("pair_acc", "ndcg", "recall", "conflict_pair_acc", "n_conflict")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


class ModalityMF(nn.Module):
    """Shared collaborative backbone + a switchable modality-weighting head.

    The head produces per-pair modality weights alpha (b, M). For the per-user
    heads the weight is driven by a user IDENTITY; under a shuffle, set
    self.user_perm so the identity becomes pi(u) while the base score, q_i and
    the modality projections keep using the TRUE u.
    """

    def __init__(self, n_users, n_items, feat, mode="pum", user_perm=None, d=MFDIM):
        super().__init__()
        self.mode = mode
        self.mods = list(feat.keys())
        M = len(self.mods)
        self.pu = nn.Embedding(n_users, d)
        self.qv = nn.Embedding(n_items, d)
        self.bv = nn.Embedding(n_items, 1)
        nn.init.normal_(self.pu.weight, std=0.01)
        nn.init.normal_(self.qv.weight, std=0.01)
        nn.init.zeros_(self.bv.weight)
        # per-modality item projection e_m(i) and modality-specific user taste g_m(p_u)
        self.proj = nn.ModuleDict()
        self.gproj = nn.ModuleDict()
        for m in self.mods:
            self.proj[m] = nn.Linear(feat[m].shape[1], d, bias=False)
            self.gproj[m] = nn.Linear(d, d, bias=False)
        # feature tensors indexed by COMPACT item id, held as a plain dict (NOT
        # buffers) so .to(DEV) does NOT force them onto GPU -- large item sets can
        # stay on CPU; score() gathers per batch and moves only the slice.
        self._feat = feat
        # --- modality-weight head. All heads start at a uniform softmax (== GM),
        # so <H>-real - GM isolates the value of making the weight per-user. ---
        if mode == "gm":
            self.alpha = nn.Parameter(torch.zeros(M))               # shared logits
        elif mode == "gmc":
            # CAPACITY-MATCHED GLOBAL baseline. Same MLP as MWN (Linear-ReLU-Linear,
            # bit-for-bit identical capacity) but the gate reads the ITEM content
            # embedding q_i, NOT a user identity. Weights adapt per item, never per
            # user -> no user<->weight binding (a reference arm, no shuffle needed).
            # If GMc ~= MWN on 27K, MWN's apparent gain is content-adaptive capacity,
            # not user-specific personalization. Zeroed output => uniform start (==GM).
            self.gmc = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, M))
            nn.init.zeros_(self.gmc[2].weight); nn.init.zeros_(self.gmc[2].bias)
        elif mode == "pum":
            self.alpha = nn.Embedding(n_users, M)
            nn.init.zeros_(self.alpha.weight)                       # uniform start
        elif mode == "att":
            self.att_q = nn.Linear(d, d, bias=False)
            self.att_k = nn.Parameter(torch.zeros(M, d))            # zero => uniform start
        elif mode == "mwn":
            self.mwn = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, M))
            nn.init.zeros_(self.mwn[2].weight); nn.init.zeros_(self.mwn[2].bias)
        elif mode in ("attd", "mwnd"):
            # Phase-3 robustness: DECOUPLE the gate-driving identity from the shared
            # collaborative p_u. The gate reads a DEDICATED per-user embedding, so an
            # eval-time shuffle scrambles ONLY the weight<->user binding -- it can no
            # longer corrupt gate input quality by feeding a mismatched, co-adapted
            # p_u into the high-capacity head (the confound that inflates att/mwn
            # real-shuf). Starts uniform (== GM) since the output layer is zeroed.
            self.gate_emb = nn.Embedding(n_users, d)
            nn.init.normal_(self.gate_emb.weight, std=0.01)
            if mode == "attd":
                self.att_q = nn.Linear(d, d, bias=False)
                self.att_k = nn.Parameter(torch.zeros(M, d))
            else:
                self.mwn = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, M))
                nn.init.zeros_(self.mwn[2].weight); nn.init.zeros_(self.mwn[2].bias)
        elif mode == "guider":
            self.gd_U = nn.Embedding(n_users, GD_RANK)
            self.gd_V = nn.Parameter(torch.zeros(GD_RANK, M))       # zero => uniform start
            nn.init.normal_(self.gd_U.weight, std=0.01)
        if mode != "bpr":
            # bounded gate: modality term in [-scale, scale] so it CORRECTS the
            # collaborative score instead of crowding it out (raw dot products let
            # the high-capacity modality path replace collaboration -- first-smoke
            # artifact). scale is shared/global, never per-user.
            self.scale = nn.Parameter(torch.tensor(1.0))
        if user_perm is not None:
            self.register_buffer("user_perm", user_perm)
        else:
            self.user_perm = None

    def _alpha(self, u, it=None):
        """Per-pair modality weights (b, M). For per-user heads the driving
        identity is pi(u) when user_perm is set, else the true u. GMc is global:
        it reads the item content embedding q_i, carrying no user identity."""
        if self.mode == "gm":
            return torch.softmax(self.alpha, 0).unsqueeze(0).expand(u.shape[0], -1)
        if self.mode == "gmc":
            return torch.softmax(self.gmc(self.qv(it)), dim=1)     # item-keyed, no user id
        ui = self.user_perm[u] if self.user_perm is not None else u
        if self.mode == "pum":
            logits = self.alpha(ui)
        elif self.mode == "att":
            q = self.att_q(self.pu(ui))                             # (b, d)
            logits = q @ self.att_k.t() / (q.shape[1] ** 0.5)       # (b, M)
        elif self.mode == "mwn":
            logits = self.mwn(self.pu(ui))                          # (b, M)
        elif self.mode == "attd":
            q = self.att_q(self.gate_emb(ui))                      # dedicated gate id
            logits = q @ self.att_k.t() / (q.shape[1] ** 0.5)
        elif self.mode == "mwnd":
            logits = self.mwn(self.gate_emb(ui))                   # dedicated gate id
        elif self.mode == "guider":
            logits = self.gd_U(ui) @ self.gd_V                      # (b, M)
        else:
            raise ValueError(self.mode)
        return torch.softmax(logits, dim=1)

    def score(self, u, it):
        base = self.bv(it).squeeze(1) + (self.pu(u) * self.qv(it)).sum(1)
        if self.mode == "bpr":
            return base
        pu = self.pu(u)                                            # TRUE u for taste
        a = self._alpha(u, it)                                      # (b, M)
        dev = pu.device
        mod = torch.zeros(u.shape[0], device=dev)
        for k, m in enumerate(self.mods):
            fm = self._feat[m]
            idx = it if it.device == fm.device else it.to(fm.device)
            e_m = nn.functional.normalize(self.proj[m](fm[idx].to(dev)), dim=1)
            g_m = nn.functional.normalize(self.gproj[m](pu), dim=1)
            c_m = (g_m * e_m).sum(1)                                # cosine in [-1,1]
            mod = mod + a[:, k] * c_m
        return base + self.scale * mod


def train(model, pairs01, epochs, seed, lr=1e-2, wd=1e-6, B=8192):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    P = torch.from_numpy(pairs01).to(DEV)
    for ep in range(epochs):
        perm = torch.randperm(len(P), device=DEV)
        for i in range(0, len(P), B):
            b = P[perm[i:i + B]]
            u, vi, vj = b[:, 0], b[:, 1], b[:, 2]
            diff = model.score(u, vi) - model.score(u, vj)
            loss = nn.functional.softplus(-diff).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


@torch.no_grad()
def evaluate(model, pairs2, n_items, seed, conflict_users=None, activity=None):
    """Held-out env2: pairwise ranking accuracy on EXPOSURE pairs (faithful metric,
    no random-negative exposure bias) + listwise NDCG@20/Recall@20 vs sampled negs."""
    P = torch.from_numpy(pairs2).to(DEV)
    u, vi, vj = P[:, 0], P[:, 1], P[:, 2]
    B = 16384
    acc = np.empty(len(pairs2), dtype=np.float32)
    for i in range(0, len(pairs2), B):
        sl = slice(i, i + B)
        acc[sl] = (model.score(u[sl], vi[sl]) > model.score(u[sl], vj[sl])).float().cpu().numpy()
    rng = np.random.RandomState(seed)
    negs = torch.from_numpy(rng.randint(0, n_items, size=(len(pairs2), N_NEG_EVAL))).to(DEV)
    up = torch.from_numpy(pairs2[:, 0]).to(DEV)
    pp = torch.from_numpy(pairs2[:, 1]).to(DEV)
    ndcg, recall = [], []
    Bl = 2048
    for i in range(0, len(pairs2), Bl):
        sl = slice(i, i + Bl)
        uu, pos, ng = up[sl], pp[sl], negs[sl]
        ps = model.score(uu, pos).unsqueeze(1)                          # (b,1)
        b = uu.shape[0]
        ur = uu.unsqueeze(1).expand(-1, N_NEG_EVAL).reshape(-1)
        ns = model.score(ur, ng.reshape(-1)).reshape(b, N_NEG_EVAL)     # (b,neg)
        rank = (ns > ps).sum(1).cpu().numpy()
        for rk in rank:
            hit = rk < K
            recall.append(1.0 if hit else 0.0)
            ndcg.append(1.0 / np.log2(rk + 2) if hit else 0.0)
    by_user = pd.DataFrame({"u": pairs2[:, 0], "a": acc}).groupby("u")["a"].mean()
    conf = float("nan"); nconf = 0
    if conflict_users:
        cu = [x for x in by_user.index if x in conflict_users]
        if cu:
            conf = float(by_user.loc[cu].mean()); nconf = len(cu)
    # H2 cold-start test: pairwise acc sliced by user activity decile (per-pair mean,
    # same convention as the global pair_acc). NaN for deciles with no eval pairs.
    decile_acc = None
    if activity is not None:
        ua = activity[pairs2[:, 0]]
        decile_acc = [float(acc[ua == d].mean()) if np.any(ua == d) else float("nan")
                      for d in range(10)]
    return dict(pair_acc=float(acc.mean()), ndcg=float(np.mean(ndcg)),
                recall=float(np.mean(recall)), conflict_pair_acc=conf, n_conflict=nconf,
                decile_acc=decile_acc)


@torch.no_grad()
def full_alpha(model, n_users, bs=100000):
    """Per-user modality weights (n_users, M) under the TRUE identity (user_perm None)."""
    outs = []
    for i in range(0, n_users, bs):
        u = torch.arange(i, min(i + bs, n_users), device=DEV)
        outs.append(model._alpha(u).float().cpu().numpy())
    return np.concatenate(outs, 0)


def shuf_eval(model, perm_draws, pairs2_mf, n_items, seed, conflict_users, activity=None):
    """<H>-shuf: freeze the trained per-user head, scramble only the weight<->user
    binding at eval, average over within-decile permutation draws."""
    runs = []
    for pdraw in perm_draws:
        model.user_perm = pdraw
        runs.append(evaluate(model, pairs2_mf, n_items, seed, conflict_users, activity))
    model.user_perm = None
    agg = {k: float(np.mean([r[k] for r in runs])) for k in METRIC_KEYS}
    agg["_pair_acc_std"] = float(np.std([r["pair_acc"] for r in runs], ddof=1))
    if activity is not None:
        agg["decile_acc"] = np.nanmean(
            np.array([r["decile_acc"] for r in runs], dtype=float), 0).tolist()
    return agg



def build_pairs_binary(df, seed=0):
    """BPR pair builder for binary implicit feedback (no watch-ratio, no sessions).

    Splits each user's interactions into env0(60%), env1(20%), env2(20%) by
    chronological order (or row order if no timestamp). For each env, samples
    up to MAX_PAIRS_PER_USER_ENV (user, pos, neg) BPR triples: pos drawn from
    the user's items in that env, neg drawn uniformly from all items NOT
    interacted by that user. Returns {0: arr, 1: arr, 2: arr} of int64 (N,3)
    arrays matching the format expected by stage5.py downstream code.
    """
    MAX_PPU = 200
    rng = np.random.RandomState(seed)

    all_items = np.unique(df["item_id"].values)
    n_items_all = int(all_items.max()) + 1

    out = {e: [] for e in range(3)}
    for uid, grp in df.groupby("user_id"):
        items = grp["item_id"].values  # already in row order = chronological
        n = len(items)
        # 60/20/20 split
        c0 = max(1, int(n * 0.6))
        c1 = max(1, int(n * 0.2))
        splits = [items[:c0], items[c0:c0+c1], items[c0+c1:]]
        user_set = set(items.tolist())
        for e, pos_items in enumerate(splits):
            if len(pos_items) == 0:
                continue
            n_pairs = min(MAX_PPU, len(pos_items))
            pos_draw = pos_items[rng.randint(0, len(pos_items), size=n_pairs)]
            # rejection sample negatives
            neg_draw = []
            attempts = 0
            while len(neg_draw) < n_pairs and attempts < n_pairs * 20:
                cands = rng.randint(0, n_items_all, size=n_pairs * 2)
                for c in cands:
                    if c not in user_set and len(neg_draw) < n_pairs:
                        neg_draw.append(c)
                attempts += 1
            if len(neg_draw) < n_pairs:
                continue
            for p, n_ in zip(pos_draw, neg_draw[:n_pairs]):
                out[e].append((uid, int(p), int(n_)))
    return {e: np.array(v, dtype=np.int64).reshape(-1, 3)
            if v else np.empty((0, 3), dtype=np.int64)
            for e, v in out.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--implant", type=float, default=0.0,
                    help="sensitivity calibration: fraction of each user's pairs "
                         "forced to follow a per-user driver modality (half tag-, "
                         "half music-driven; opposite best modality). >0 plants a "
                         "ground-truth personalization each head SHOULD recover.")
    ap.add_argument("--heads", default=",".join(HEADS),
                    help="comma-sep subset of per-user heads to audit")
    ap.add_argument("--feat-cpu", action="store_true",
                    help="keep modality feature buffers on CPU (large item sets)")
    ap.add_argument("--n_perm", type=int, default=5,
                    help="within-decile shuffle draws averaged for -shuf "
                         "(raise to report permutation-variance robustness)")
    ap.add_argument("--gmc", action="store_true",
                    help="add GMc: a capacity-matched GLOBAL baseline (same MLP as "
                         "MWN but keyed on item content q_i, no user identity). If "
                         "GMc ties MWN, MWN's gain is capacity, not personalization.")
    args = ap.parse_args()
    seed = args.seed
    heads = [h for h in args.heads.split(",") if h]
    np.random.seed(seed); torch.manual_seed(seed)

    meta = json.load(open(os.path.join(WORK, "meta.json")))
    fz = np.load(os.path.join(WORK, "features.npz"))
    df = pd.read_parquet(os.path.join(WORK, "log.parquet"))
    # Support both legacy TSV key names and generic modality keys from meta.json
    if "modalities" in meta:
        channels = {m: fz[m] for m in meta["modalities"]}
    else:
        channels = {"tag": fz["F_tag"], "music": fz["F_music"], "meta": fz["F_meta"]}
    mod_list = list(channels)
    n_users = meta["n_users"]
    n_videos = meta.get("n_videos", meta.get("n_items"))
    if n_videos is None:
        n_videos = max(values.shape[0] for values in channels.values())

    log("building session pairs...")
    if "urow" in df.columns:
        pairs = S1.build_pairs(df)
    else:
        pairs = build_pairs_binary(df, seed=seed)

    # optional signal implant (reuses stage4's oracle) BEFORE forming train/test.
    driver = None; S4 = None
    if args.implant > 0:
        import stage4 as S4
        driver = S4.assign_drivers(n_users, seed)
        orng = np.random.RandomState(8000 + seed)
        oscore = {m: (channels[m] @ orng.randn(channels[m].shape[1]).astype(np.float32))
                  for m in channels}
        pairs = S4.implant_pairs(pairs, driver, oscore, mod_list, args.implant, seed)
        log(f"IMPLANT alpha={args.implant}: tag-driven={int((driver==0).sum())} "
            f"music-driven={int((driver==1).sum())}")

    pairs01 = np.concatenate([pairs[0], pairs[1]])
    pairs2 = pairs[2]
    log(f"train pairs {len(pairs01):,}, test(env2) pairs {len(pairs2):,}")

    # compact item space (see stage2): only observed items get MF params/features
    mf_items = np.unique(np.concatenate([pairs01[:, 1:3].ravel(), pairs2[:, 1:3].ravel()]))
    n_items = len(mf_items)

    def remap(P):
        Q = P.copy()
        Q[:, 1] = np.searchsorted(mf_items, P[:, 1])
        Q[:, 2] = np.searchsorted(mf_items, P[:, 2])
        return Q
    pairs01_mf, pairs2_mf = remap(pairs01), remap(pairs2)
    log(f"MF compact items: {n_items:,} (of {n_videos:,} videos)")

    fdev = "cpu" if args.feat_cpu else DEV
    feat = {m: torch.from_numpy(channels[m][mf_items].astype(np.float32)).to(fdev)
            for m in channels}
    log("feat dims:", {m: tuple(feat[m].shape) for m in feat}, "on", fdev)

    # activity decile per user (by #train pairs) for the shuffle control
    pc = pd.Series(pairs01[:, 0]).value_counts()
    activity = np.zeros(n_users, dtype=int)
    if len(pc) > 10:
        activity[pc.index.values] = pd.qcut(pc.rank(method="first"), 10, labels=False).values

    # within-decile permutation draws for the EVAL-TIME shuffle (see module docstring)
    N_PERM = args.n_perm
    rng = np.random.RandomState(777 + seed)
    perm_draws = []
    for _ in range(N_PERM):
        perm = np.arange(n_users)
        for dec in np.unique(activity):
            idx = np.where(activity == dec)[0]
            perm[idx] = idx[rng.permutation(len(idx))]
        perm_draws.append(torch.from_numpy(perm).long().to(DEV))

    seen = np.zeros(n_users, dtype=bool)
    seen[pd.unique(pairs01[:, 0])] = True

    def train_one(name):
        m = ModalityMF(n_users, n_items, feat, mode=MODE[name], user_perm=None).to(DEV)
        return train(m, pairs01_mf, args.epochs, seed)

    metrics = {}; contrasts = {}; capture = {}; glob_info = {}

    # --- references shared by every head ---
    ref_arms = ["BPR", "GM"]
    if args.gmc:
        ref_arms.append("GMc")                                      # capacity-matched global
    for name in ref_arms:
        mdl = train_one(name)
        ev = evaluate(mdl, pairs2_mf, n_items, seed, None, activity)
        metrics[name] = {k: ev[k] for k in METRIC_KEYS}
        metrics[name]["decile_acc"] = ev["decile_acc"]
        log(f"[{name}] pairAcc={ev['pair_acc']:.4f} NDCG@20={ev['ndcg']:.4f} "
            f"Recall@20={ev['recall']:.4f}")
        del mdl
        if DEV == "cuda":
            torch.cuda.empty_cache()

    contrasts["GM_minus_BPR"] = metrics["GM"]["pair_acc"] - metrics["BPR"]["pair_acc"]
    if args.gmc:
        # capacity, isolated from user identity: GMc vs GM = value of MLP capacity
        # alone; a head that only ties MWN means its gain is capacity, not per-user.
        contrasts["GMc_minus_GM"] = metrics["GMc"]["pair_acc"] - metrics["GM"]["pair_acc"]

    # --- audit each per-user head: train real, derive its own conflict slice &
    #     capture, eval real, then freeze-and-permute for -shuf ---
    for H in heads:
        mdl = train_one(H)
        a_all = full_alpha(mdl, n_users)                            # (n_users, M) true id
        glob_w = a_all[seen].mean(0); gb = int(glob_w.argmax())
        top_mod = a_all.argmax(1)
        conflict_users = set(np.where(seen & (top_mod != gb))[0].tolist())
        glob_info[H] = dict(global_weights=glob_w.tolist(), global_best_idx=gb,
                            n_conflict=len(conflict_users),
                            alpha_user_std=np.round(a_all[seen].std(0), 4).tolist())
        log(f"[{H}] global weights {np.round(glob_w,3)} best={gb}; conflict "
            f"{len(conflict_users):,}/{int(seen.sum()):,}; alpha std {glob_info[H]['alpha_user_std']}")

        if driver is not None:
            ti, mci = 0, 1  # use first two modalities for capture AUROC (generic)
            dsc = a_all[:, ti] - a_all[:, mci]
            v = seen & (driver >= 0); lab = (driver[v] == 0).astype(int)
            au = S4.std_auroc(lab, dsc[v]) if lab.sum() and (1 - lab).sum() else float("nan")
            capture[H] = float(au)
            log(f"[IMPLANT][{H}] capture AUROC (alpha_tag-alpha_music vs driver) = {au:.3f}")

        ev = evaluate(mdl, pairs2_mf, n_items, seed, conflict_users, activity)
        metrics[f"{H}-real"] = {k: ev[k] for k in METRIC_KEYS}
        metrics[f"{H}-real"]["decile_acc"] = ev["decile_acc"]
        sh = shuf_eval(mdl, perm_draws, pairs2_mf, n_items, seed, conflict_users, activity)
        metrics[f"{H}-shuf"] = {k: sh[k] for k in METRIC_KEYS}
        metrics[f"{H}-shuf"]["decile_acc"] = sh["decile_acc"]
        metrics[f"{H}-shuf"]["_pair_acc_std"] = sh["_pair_acc_std"]
        log(f"[{H}-real] pairAcc={ev['pair_acc']:.4f} conflictAcc={ev['conflict_pair_acc']:.4f} | "
            f"[{H}-shuf] pairAcc={sh['pair_acc']:.4f} (+-{sh['_pair_acc_std']:.4f}) "
            f"conflictAcc={sh['conflict_pair_acc']:.4f}")

        contrasts[f"{H}_minus_GM"] = metrics[f"{H}-real"]["pair_acc"] - metrics["GM"]["pair_acc"]
        if args.gmc:
            # does the per-user head beat a same-capacity global? if ~0, its edge
            # over plain GM is capacity (matched by GMc), not user personalization.
            contrasts[f"{H}_minus_GMc"] = (metrics[f"{H}-real"]["pair_acc"]
                                           - metrics["GMc"]["pair_acc"])
        contrasts[f"{H}real_minus_{H}shuf"] = (metrics[f"{H}-real"]["pair_acc"]
                                               - metrics[f"{H}-shuf"]["pair_acc"])
        contrasts[f"conflict_{H}real_minus_{H}shuf"] = (
            metrics[f"{H}-real"]["conflict_pair_acc"] - metrics[f"{H}-shuf"]["conflict_pair_acc"])
        del mdl
        if DEV == "cuda":
            torch.cuda.empty_cache()

    log("[AUDIT] pairAcc contrasts:", {k: round(v, 4) for k, v in contrasts.items()})
    log("  key verdict per head = <H>real_minus_<H>shuf; ~0 => personalization is not real")

    out = dict(args=vars(args), heads=heads, implant=args.implant,
               capture_auroc=capture, glob_info=glob_info,
               metrics=metrics, contrasts=contrasts)
    tag = f"_implant{args.implant}" if args.implant > 0 else ""
    json.dump(out, open(os.path.join(WORK, f"stage5_seed{seed}{tag}.json"), "w"), indent=2)
    log(f"saved stage5_seed{seed}{tag}.json")


if __name__ == "__main__":
    main()
