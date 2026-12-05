#!/usr/bin/env python3
"""CrossFit-Disagree Stage-1 feasibility on KuaiRand-Pure.

Validates the certificate mechanism (M1) before building the full model:
  A) planted channel noise should lower that channel's certificates
  B) certificates should be stable across random seeds
  C) user-level top-certificate channel should beat the global top channel
     at predicting heldout ranking pairs for "conflict" users

Feature channels (stand-ins for visual/audio/text until MicroLens run):
  tag   - multi-hot content categories
  music - music_type one-hot + hashed music_id buckets
  meta  - video_type/upload_type one-hot + duration decile

Usage:
  python stage1.py prep   --data-dir <dir with KuaiRand-Pure/data>
  python stage1.py run    --seed 0 [--noise-channel tag --noise-frac 0.5]
  python stage1.py report
"""
import argparse, glob, hashlib, json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

WORK = os.environ.get("CF_WORK", "./work")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MIN_EXPO = 30          # min qualified exposures per user
WR_GAP = 0.2           # watch-ratio gap for a valid pair
SESS_MS = 30 * 60 * 1000
MAX_PAIRS_PER_USER_ENV = 60
N_DONORS = 3
GAMMA = 1.0            # LCB multiplier
EMB = 32
HID = 64
EPOCHS = 4
LR = 1e-3
BATCH = 4096


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ---------------------------------------------------------------- prep
def cmd_prep(args):
    os.makedirs(WORK, exist_ok=True)
    dd = args.data_dir
    logs = sorted(glob.glob(os.path.join(dd, "**", "log_standard*.csv"), recursive=True))
    assert logs, f"no log_standard*.csv under {dd}"
    log("loading logs:", [os.path.basename(p) for p in logs])
    usecols = ["user_id", "video_id", "time_ms", "play_time_ms", "duration_ms"]
    df = pd.concat([pd.read_csv(p, usecols=usecols) for p in logs], ignore_index=True)
    df = df[(df.duration_ms > 1000) & (df.play_time_ms >= 0)]
    df["wr"] = (df.play_time_ms / df.duration_ms).clip(0, 5)
    df = df.sort_values(["user_id", "time_ms"]).reset_index(drop=True)
    log(f"{len(df):,} exposures, {df.user_id.nunique():,} users, {df.video_id.nunique():,} videos")

    # per-user tercile env split by exposure count
    df["rk"] = df.groupby("user_id").cumcount()
    cnt = df.groupby("user_id")["rk"].transform("max") + 1
    df = df[cnt >= MIN_EXPO].copy()
    cnt = df.groupby("user_id")["rk"].transform("max") + 1
    df["env"] = np.minimum((df.rk * 3 // cnt).astype(int), 2)
    log(f"after MIN_EXPO={MIN_EXPO}: {len(df):,} exposures, {df.user_id.nunique():,} users")

    # video features
    basic = sorted(glob.glob(os.path.join(dd, "**", "video_features_basic*.csv"), recursive=True))
    stat = sorted(glob.glob(os.path.join(dd, "**", "video_features_statistic*.csv"), recursive=True))
    assert basic, "video_features_basic*.csv not found"
    vb = pd.read_csv(basic[0])
    vb = vb.drop_duplicates("video_id").set_index("video_id")
    vids = pd.Index(sorted(df.video_id.unique()))
    vb = vb.reindex(vids)

    # --- channel: tag (multi-hot)
    tag_lists = vb["tag"].fillna("").astype(str).str.split(",")
    all_tags = sorted({t for lst in tag_lists for t in lst if t not in ("", "nan")}, key=lambda x: float(x))
    tag_idx = {t: i for i, t in enumerate(all_tags)}
    F_tag = np.zeros((len(vids), len(all_tags)), dtype=np.float32)
    for r, lst in enumerate(tag_lists):
        for t in lst:
            if t in tag_idx:
                F_tag[r, tag_idx[t]] = 1.0

    # --- channel: music (music_type one-hot + hashed music_id)
    mt = pd.get_dummies(vb["music_type"].fillna(-1).astype(int), prefix="mt").values.astype(np.float32)
    NH = 32
    mid = vb["music_id"].fillna(-1).astype(np.int64).values
    F_hash = np.zeros((len(vids), NH), dtype=np.float32)
    for r, m in enumerate(mid):
        if m >= 0:
            F_hash[r, int(hashlib.md5(str(m).encode()).hexdigest(), 16) % NH] = 1.0
    F_music = np.concatenate([mt, F_hash], axis=1)

    # --- channel: meta (video_type/upload_type one-hot + duration decile)
    vt = pd.get_dummies(vb["video_type"].fillna("NA").astype(str), prefix="vt").values.astype(np.float32)
    ut_col = vb["upload_type"].fillna("NA").astype(str)
    top_ut = ut_col.value_counts().index[:8]
    ut = pd.get_dummies(ut_col.where(ut_col.isin(top_ut), "OTHER"), prefix="ut").values.astype(np.float32)
    dur = vb["video_duration"].fillna(vb["video_duration"].median()).values
    ddec = pd.qcut(dur, 10, labels=False, duplicates="drop")
    # NOTE: duration is a cheat feature (mechanically coupled with watch_ratio),
    # so it is kept ONLY as a donor-matching key (ddec) and never enters any
    # channel. The 'meta' channel keeps weak content-form attributes: source
    # type + aspect-ratio bucket (portrait/landscape) + visibility.
    w = vb["server_width"].fillna(0).values.astype(float)
    h = vb["server_height"].fillna(1).values.astype(float)
    aspect = np.divide(w, np.maximum(h, 1))
    abin = np.digitize(aspect, [0.5, 0.85, 1.15, 1.8])  # 5 buckets
    F_asp = np.eye(5, dtype=np.float32)[abin]
    vis = pd.get_dummies(vb["visible_status"].fillna(-1).astype(int), prefix="vis").values.astype(np.float32)
    F_meta = np.concatenate([vt, ut, F_asp, vis], axis=1)

    # matching keys: first tag, duration decile, popularity decile
    first_tag = np.array([tag_idx.get(lst[0], -1) if lst and lst[0] in tag_idx else -1 for lst in tag_lists])
    if stat:
        vs = pd.read_csv(stat[0]).drop_duplicates("video_id").set_index("video_id").reindex(vids)
        pop = vs["show_cnt"].fillna(0).values
    else:
        pop = df.groupby("video_id").size().reindex(vids).fillna(0).values
    pdec = pd.qcut(np.argsort(np.argsort(pop)).astype(float), 10, labels=False).astype(int)

    vid2row = {v: r for r, v in enumerate(vids)}
    df["vrow"] = df.video_id.map(vid2row)
    u_ids = sorted(df.user_id.unique())
    u2row = {u: r for r, u in enumerate(u_ids)}
    df["urow"] = df.user_id.map(u2row)

    np.savez_compressed(
        os.path.join(WORK, "features.npz"),
        F_tag=F_tag, F_music=F_music, F_meta=F_meta,
        first_tag=first_tag, ddec=np.asarray(ddec, dtype=int), pdec=pdec)
    df[["urow", "vrow", "time_ms", "wr", "env"]].to_parquet(os.path.join(WORK, "log.parquet"))
    json.dump({"n_users": len(u_ids), "n_videos": len(vids),
               "dims": {"tag": F_tag.shape[1], "music": F_music.shape[1], "meta": F_meta.shape[1]}},
              open(os.path.join(WORK, "meta.json"), "w"))
    log("prep done.", json.load(open(os.path.join(WORK, "meta.json"))))


# ---------------------------------------------------------------- pairs & donors
def build_pairs(df):
    """Within-user 30-min-session pairs with wr gap >= WR_GAP. Returns per-env arrays.

    Pair validity is unchanged from the exhaustive definition: two items of the
    same user+env whose timestamps are within SESS_MS of each other and whose
    watch-ratio gap is >= WR_GAP; the higher-wr item is the positive. To stay
    tractable on dense datasets (27K users have thousands of exposures each, so
    exhaustive O(L^2) enumeration explodes), we SAMPLE up to
    MAX_PAIRS_PER_USER_ENV valid pairs per user+env instead of enumerating all
    then subsampling: draw a random anchor a, use searchsorted to find the
    30-min window end, draw a partner within it, keep the pair if the wr gap
    qualifies. Same validity criteria, bounded work per user+env."""
    out = {e: [] for e in range(3)}
    arr = df[["urow", "vrow", "time_ms", "wr", "env"]].values
    order = np.lexsort((arr[:, 2], arr[:, 0]))
    arr = arr[order]
    # user boundaries without iterating all rows (27K users vs 300M rows)
    uids = arr[:, 0].astype(np.int64)
    bnd = np.flatnonzero(np.diff(uids)) + 1
    starts = np.concatenate([[0], bnd])
    ends = np.concatenate([bnd, [len(arr)]])
    for start, i in zip(starts, ends):
            rows = arr[start:i]
            u = int(rows[0, 0])
            for e in range(3):
                sub = rows[rows[:, 4] == e]
                L = len(sub)
                if L < 2:
                    continue
                t = sub[:, 2]; wr = sub[:, 3]; v = sub[:, 1]   # t sorted within sub
                rng = np.random.RandomState(u * 3 + e)
                pairs = []
                max_att = MAX_PAIRS_PER_USER_ENV * 30
                att = 0
                while len(pairs) < MAX_PAIRS_PER_USER_ENV and att < max_att:
                    att += 1
                    a = rng.randint(L - 1)
                    end = int(np.searchsorted(t, t[a] + SESS_MS, side="right"))
                    if end - 1 <= a:
                        continue
                    b = rng.randint(a + 1, end)
                    gap = wr[a] - wr[b]
                    if abs(gap) >= WR_GAP:
                        hi, lo = (a, b) if gap > 0 else (b, a)
                        pairs.append((u, int(v[hi]), int(v[lo])))
                if pairs:
                    out[e].extend(pairs)
    return {e: np.array(v, dtype=np.int64).reshape(-1, 3) for e, v in out.items()}


def _assign_level(k, todo, need_mask, donors, lvl_used, level_id, rng, final=False):
    """Vectorized donor sampling for one matching level.

    k         : int64 key per video row (rows sharing a key are candidate donors)
    todo      : candidate rows still needing a donor (int64 array)
    need_mask : bool[nv], True where a row still needs assignment (updated in place)
    Rows whose key-group has >= N_DONORS other members are filled here (sampled
    with replacement, self-collisions deterministically shifted to a neighbour).
    If final=True, every remaining row is filled from its group (>=2) else left
    as a self-donor (delta 0), guaranteeing termination."""
    sel = todo[need_mask[todo]]
    if len(sel) == 0:
        return
    order = np.argsort(k, kind="stable")                # rows grouped by key
    ks = k[order]
    b = np.flatnonzero(np.diff(ks)) + 1
    starts = np.concatenate([[0], b])
    counts = np.concatenate([starts[1:], [len(ks)]]) - starts
    uk = ks[starts]                                     # sorted unique keys
    gid = np.searchsorted(uk, k[sel])
    cnt = counts[gid]; st = starts[gid]
    accept = cnt >= 2 if final else (cnt - 1 >= N_DONORS)
    ar = sel[accept]
    if len(ar) == 0:
        return
    acnt = cnt[accept][:, None]; ast = st[accept][:, None]
    off = (rng.random((len(ar), N_DONORS)) * acnt).astype(np.int64)
    picks = order[ast + off]
    coll = picks == ar[:, None]                         # avoid self-donor
    picks = np.where(coll, order[ast + (off + 1) % acnt], picks)
    donors[ar] = picks
    lvl_used[ar] = level_id
    need_mask[ar] = False


def build_donor_map(first_tag, ddec, pdec, seed, needed=None):
    """For each video row: N_DONORS matched donor videos via fallback levels
    (tag+dur+pop -> tag+pop -> pop). Vectorized; when `needed` is given only
    those rows are filled (the rest keep a harmless self-donor), which is the
    difference between minutes and never-finishing on 25M-video datasets."""
    rng = np.random.RandomState(seed)
    nv = len(first_tag)
    ft = np.asarray(first_tag, dtype=np.int64) + 1      # -1 -> 0, keep non-negative
    dd = np.asarray(ddec, dtype=np.int64)
    pd_ = np.asarray(pdec, dtype=np.int64)
    donors = np.repeat(np.arange(nv, dtype=np.int64)[:, None], N_DONORS, axis=1)
    lvl_used = np.zeros(nv, dtype=np.int8)
    need_mask = np.zeros(nv, dtype=bool)
    todo = np.arange(nv, dtype=np.int64) if needed is None else np.unique(np.asarray(needed, dtype=np.int64))
    need_mask[todo] = True
    key1 = (ft * 100 + dd) * 100 + pd_                  # tag + dur-decile + pop-decile
    key2 = ft * 100 + pd_                               # tag + pop-decile
    key3 = pd_                                          # pop-decile
    _assign_level(key1, todo, need_mask, donors, lvl_used, 1, rng)
    _assign_level(key2, todo, need_mask, donors, lvl_used, 2, rng)
    _assign_level(key3, todo, need_mask, donors, lvl_used, 3, rng)
    _assign_level(key3, todo, need_mask, donors, lvl_used, 4, rng, final=True)
    return donors, lvl_used


# ---------------------------------------------------------------- probe
class Probe(nn.Module):
    def __init__(self, n_users, fdim):
        super().__init__()
        self.emb = nn.Embedding(n_users, EMB)
        self.mlp = nn.Sequential(nn.Linear(EMB + fdim, HID), nn.ReLU(), nn.Linear(HID, 1))

    def forward(self, u, f):
        return self.mlp(torch.cat([self.emb(u), f], dim=1)).squeeze(1)


def train_probe(n_users, F, pairs_train, seed):
    torch.manual_seed(seed)
    model = Probe(n_users, F.shape[1]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    Ft = torch.from_numpy(F).to(DEV)
    P = torch.from_numpy(pairs_train).to(DEV)
    for ep in range(EPOCHS):
        perm = torch.randperm(len(P), device=DEV)
        tot = 0.0
        for i in range(0, len(P), BATCH):
            b = P[perm[i:i + BATCH]]
            u, vi, vj = b[:, 0], b[:, 1], b[:, 2]
            loss = nn.functional.softplus(-(model(u, Ft[vi]) - model(u, Ft[vj]))).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
    model.eval()
    return model


@torch.no_grad()
def pair_losses(model, F, pairs, swap_map=None):
    """softplus pairwise loss per pair; swap_map: vrow->donor vrow (channel swap)."""
    Ft = torch.from_numpy(F).to(DEV)
    P = torch.from_numpy(pairs).to(DEV)
    out = torch.zeros(len(P), device=DEV)
    for i in range(0, len(P), BATCH):
        b = P[i:i + BATCH]
        u, vi, vj = b[:, 0], b[:, 1], b[:, 2]
        if swap_map is not None:
            vi = swap_map.to(DEV)[vi]
            vj = swap_map.to(DEV)[vj]
        out[i:i + BATCH] = nn.functional.softplus(-(model(u, Ft[vi]) - model(u, Ft[vj])))
    return out.cpu().numpy()


# ---------------------------------------------------------------- run
def cmd_run(args):
    meta = json.load(open(os.path.join(WORK, "meta.json")))
    fz = np.load(os.path.join(WORK, "features.npz"))
    df = pd.read_parquet(os.path.join(WORK, "log.parquet"))
    channels = {"tag": fz["F_tag"], "music": fz["F_music"], "meta": fz["F_meta"]}
    n_users = meta["n_users"]
    seed = args.seed
    np.random.seed(seed)

    # planted noise: for noise-frac of users, channel features come from a random donor
    noise_users = np.array([], dtype=np.int64)
    if args.noise_channel:
        rng = np.random.RandomState(1000 + seed)
        all_u = np.arange(n_users)
        noise_users = rng.choice(all_u, int(len(all_u) * args.noise_frac), replace=False)
        log(f"planting noise: channel={args.noise_channel} users={len(noise_users)}")

    log("building session pairs...")
    pairs = build_pairs(df)
    for e in range(3):
        log(f"  env{e}: {len(pairs[e]):,} pairs, {len(np.unique(pairs[e][:, 0])):,} users")

    # donors are only needed for videos that appear in pairs -> restrict to them
    needed = np.unique(np.concatenate([pairs[e][:, 1:3].ravel() for e in range(3) if len(pairs[e])]))
    donors, lvl_used = build_donor_map(fz["first_tag"], fz["ddec"], fz["pdec"], seed, needed=needed)
    log(f"donor matching levels (over {len(needed):,} paired videos):", np.bincount(lvl_used, minlength=5).tolist())
    # planted noise uses a RANDOM (unmatched) video's features to truly sever the
    # modality-preference link; certificate measurement still uses matched donors
    # as a controlled counterfactual.
    rand_map = np.random.RandomState(2000 + seed).permutation(len(fz["first_tag"]))

    # noise application = per (noisy user, video): use donor-0 features for that channel
    noisy_set = set(noise_users.tolist())

    def apply_noise(pair_arr, ch):
        """Return per-pair effective vrow arrays given planted noise for channel ch."""
        vi, vj = pair_arr[:, 1].copy(), pair_arr[:, 2].copy()
        if args.noise_channel == ch and len(noisy_set):
            mask = np.isin(pair_arr[:, 0], noise_users)
            vi[mask] = rand_map[vi[mask]]
            vj[mask] = rand_map[vj[mask]]
        return np.stack([pair_arr[:, 0], vi, vj], axis=1)

    results = {}
    for ch, F in channels.items():
        log(f"=== channel {ch} (dim {F.shape[1]}) ===")
        per_fold = {}
        for held in range(3):
            tr = np.concatenate([apply_noise(pairs[e], ch) for e in range(3) if e != held])
            he = apply_noise(pairs[held], ch)
            model = train_probe(n_users, F, tr, seed * 10 + held)
            base = pair_losses(model, F, he)
            # matched permutation: swap channel features of both items via donors
            deltas = np.zeros(len(he))
            for d in range(N_DONORS):
                sm = torch.from_numpy(donors[:, d])
                deltas += pair_losses(model, F, he, swap_map=sm) - base
            deltas /= N_DONORS
            u = he[:, 0]
            s = pd.DataFrame({"u": u, "d": deltas}).groupby("u")["d"].agg(["mean", "count"])
            per_fold[held] = s
            log(f"  fold{held}: mean delta {deltas.mean():+.4f} over {len(he):,} pairs")
        # aggregate: mean over folds - GAMMA * se
        allu = sorted(set().union(*[set(s.index) for s in per_fold.values()]))
        M = np.full((len(allu), 3), np.nan)
        uix = {u: i for i, u in enumerate(allu)}
        for f, s in per_fold.items():
            M[[uix[u] for u in s.index], f] = s["mean"].values
        nf = (~np.isnan(M)).sum(1)
        mu = np.nanmean(M, axis=1)
        sd = np.nanstd(M, axis=1, ddof=1)
        se = np.where(nf > 1, sd / np.sqrt(nf), np.nan)
        r = np.where(nf > 1, mu - GAMMA * np.nan_to_num(se), mu)  # shrink-free simple version
        results[ch] = pd.DataFrame({"urow": allu, "r": r, "mu": mu, "n_folds": nf})

    tagname = f"seed{seed}" + (f"_noise-{args.noise_channel}-{args.noise_frac}" if args.noise_channel else "")
    out = os.path.join(WORK, f"certs_{tagname}.parquet")
    full = pd.concat([d.assign(channel=ch) for ch, d in results.items()])
    full.to_parquet(out)
    np.save(os.path.join(WORK, f"noise_users_{tagname}.npy"), noise_users)
    log("saved", out)

    # C) quick predictive check on env2 pairs: user-top channel vs global-top channel
    piv = full.pivot_table(index="urow", columns="channel", values="r")
    glob_best = full.groupby("channel")["r"].mean().idxmax()
    he = pairs[2]
    models = {}
    for ch, F in channels.items():
        models[ch] = train_probe(n_users, F, np.concatenate([pairs[0], pairs[1]]), seed * 100 + 7)
    acc = {}
    with torch.no_grad():
        for ch, F in channels.items():
            m = models[ch]
            Ft = torch.from_numpy(F).to(DEV)
            P = torch.from_numpy(he).to(DEV)
            correct = ((m(P[:, 0], Ft[P[:, 1]]) - m(P[:, 0], Ft[P[:, 2]])) > 0).cpu().numpy()
            acc[ch] = pd.DataFrame({"u": he[:, 0], "c": correct}).groupby("u")["c"].mean()
    per_user_top = piv.idxmax(axis=1).dropna()
    conflict = per_user_top[per_user_top != glob_best]
    rows = []
    for uset, name in [(per_user_top.index, "all"), (conflict.index, "conflict")]:
        a_user = np.nanmean([acc[per_user_top[u]].get(u, np.nan) for u in uset])
        a_glob = np.nanmean([acc[glob_best].get(u, np.nan) for u in uset])
        rows.append((name, len(uset), a_user, a_glob))
        log(f"[C] {name}: n={len(uset)} user-top acc={a_user:.4f} vs global-top({glob_best}) acc={a_glob:.4f}")
    json.dump({"global_best": glob_best,
               "rows": [{"group": r[0], "n": int(r[1]), "acc_user_top": float(r[2]), "acc_global_top": float(r[3])} for r in rows]},
              open(os.path.join(WORK, f"checkC_{tagname}.json"), "w"))


# ---------------------------------------------------------------- report
def cmd_report(args):
    import scipy.stats as st
    files = sorted(glob.glob(os.path.join(WORK, "certs_*.parquet")))
    log("found:", [os.path.basename(f) for f in files])
    load = lambda f: pd.read_parquet(f)

    def get(tag):
        f = os.path.join(WORK, f"certs_{tag}.parquet")
        return load(f) if os.path.exists(f) else None

    clean0, clean1 = get("seed0"), get("seed1")
    # A) noise check -- WITHIN the noisy run, compare polluted vs untouched users
    # for the noised channel. This avoids the global cert-scale shift that
    # confounds a clean-run-vs-noisy-run comparison (the noisy probe trains on
    # partially-corrupted data, moving ALL certs). Planting random-feature noise
    # for a channel should make that channel un-swappable for polluted users, so
    # their certificate must be LOWER than untouched users in the same run.
    for f in files:
        if "noise" not in f:
            continue
        tag = os.path.basename(f)[6:-8]
        noisy = load(f)
        ch = tag.split("noise-")[1].split("-")[0]
        nusers = np.load(os.path.join(WORK, f"noise_users_{tag}.npy"))
        s = noisy[noisy.channel == ch].set_index("urow")["r"]
        pol = s.index.intersection(pd.Index(nusers))
        cln = s.index.difference(pd.Index(nusers))
        mp, mc = s[pol].mean(), s[cln].mean()
        t = st.ttest_ind(s[cln], s[pol])
        log(f"[A] {tag}: cert polluted={mp:+.4f} untouched={mc:+.4f} gap={mc-mp:+.4f} "
            f"(t={t.statistic:.1f}, p={t.pvalue:.2e})  -> {'PASS' if mc > mp and t.pvalue < 1e-3 else 'CHECK'}")
    # B) seed stability
    if clean0 is not None and clean1 is not None:
        for ch in clean0.channel.unique():
            a = clean0[clean0.channel == ch].set_index("urow")["r"]
            bb = clean1[clean1.channel == ch].set_index("urow")["r"]
            common = a.index.intersection(bb.index)
            rho = st.spearmanr(a[common], bb[common]).statistic
            log(f"[B] channel {ch}: Spearman(seed0, seed1) = {rho:.3f} (n={len(common)}) -> {'PASS' if rho > 0.5 else 'CHECK'}")
    # C) summaries
    for f in sorted(glob.glob(os.path.join(WORK, "checkC_*.json"))):
        log("[C]", os.path.basename(f), json.load(open(f)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prep"); p1.add_argument("--data-dir", required=True)
    p2 = sub.add_parser("run")
    p2.add_argument("--seed", type=int, default=0)
    p2.add_argument("--noise-channel", default=None, choices=[None, "tag", "music", "meta"])
    p2.add_argument("--noise-frac", type=float, default=0.5)
    p3 = sub.add_parser("report")
    a = ap.parse_args()
    {"prep": cmd_prep, "run": cmd_run, "report": cmd_report}[a.cmd](a)
