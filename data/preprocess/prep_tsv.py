#!/usr/bin/env python3
"""Prep for the Tsinghua ShortVideo dataset (WWW'25) -> CrossFit stage1/2/3 format.

Emits the SAME artifacts as stage1.py cmd_prep so stage1/2/3 run unchanged:
  features.npz : F_tag, F_music, F_meta, first_tag, ddec, pdec
  log.parquet  : urow, vrow, time_ms, wr, env
  meta.json    : n_users, n_videos, dims (+ channel_names for humans)

Channel mapping (legacy npz keys -> real modality here):
  F_tag   = VISUAL : mean-pooled (8,256) ResNet/ViT clip features, L2-normed
  F_music = TEXT   : ASR-en transcript (word hash) + Chinese title (char-bigram
                     hash), TruncatedSVD -> 128d
  F_meta  = META   : root category one-hot + top-50 category one-hot +
                     author-fans decile one-hot
Duration stays OUT of every channel (mechanically coupled with watch-ratio);
kept only as the donor-matching key ddec, mirroring the KuaiRand decision.

Usage: CF_WORK=./work_tsv python prep_tsv.py --data-dir 
"""
import argparse, json, os, time
import numpy as np
import pandas as pd

WORK = os.environ.get("CF_WORK", "./work_tsv")
MIN_EXPO = 30


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    args = ap.parse_args()
    dd = args.data_dir
    os.makedirs(WORK, exist_ok=True)

    df = pd.read_csv(os.path.join(dd, "interaction_sampled.csv"))
    df = df.rename(columns={"pid": "video_id"})
    df = df[(df.duration > 1) & (df.watch_time >= 0)].copy()
    df["wr"] = (df.watch_time / df.duration).clip(0, 5)
    df["time_ms"] = (df.exposed_time * 1000).astype(np.int64)
    df = df.sort_values(["user_id", "time_ms"]).reset_index(drop=True)
    log(f"{len(df):,} exposures, {df.user_id.nunique():,} users, {df.video_id.nunique():,} videos")

    df["rk"] = df.groupby("user_id").cumcount()
    cnt = df.groupby("user_id")["rk"].transform("max") + 1
    df = df[cnt >= MIN_EXPO].copy()
    cnt = df.groupby("user_id")["rk"].transform("max") + 1
    df["env"] = np.minimum((df.rk * 3 // cnt).astype(int), 2)
    log(f"after MIN_EXPO={MIN_EXPO}: {len(df):,} exposures, {df.user_id.nunique():,} users")

    vids = pd.Index(sorted(df.video_id.unique()))
    nv = len(vids)
    vmeta = (df.drop_duplicates("video_id")
               .set_index("video_id")[["category_id", "root_id", "author_fans_count", "duration"]]
               .reindex(vids))

    # --- VISUAL (npz key F_tag): mean-pool (8,256) -> 256d L2
    F_vis = np.zeros((nv, 256), dtype=np.float32)
    vis_hit = 0
    for r, v in enumerate(vids):
        p = os.path.join(dd, "vfeat", f"{v}.npy")
        if os.path.exists(p):
            try:
                a = np.load(p)
                F_vis[r] = a.mean(axis=0)
                vis_hit += 1
            except Exception:
                pass
    norm = np.linalg.norm(F_vis, axis=1, keepdims=True)
    F_vis = F_vis / np.maximum(norm, 1e-8)
    log(f"visual features: {vis_hit}/{nv} covered")

    # --- TEXT (npz key F_music): ASR-en word hash + title char-bigram hash -> SVD 128
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.decomposition import TruncatedSVD
    titles = (df.drop_duplicates("video_id").set_index("video_id")["title"]
                .reindex(vids).fillna("").astype(str).tolist())
    asr, asr_hit = [], 0
    for v in vids:
        p = os.path.join(dd, "asr", f"{v}.txt")
        t = ""
        if os.path.exists(p):
            try:
                t = open(p, encoding="utf-8", errors="ignore").read()[:4000]
                asr_hit += 1
            except Exception:
                pass
        asr.append(t)
    log(f"asr texts: {asr_hit}/{nv} covered")
    hv_w = HashingVectorizer(n_features=4096, alternate_sign=False, norm="l2")
    hv_c = HashingVectorizer(n_features=4096, alternate_sign=False, norm="l2",
                             analyzer="char_wb", ngram_range=(1, 2))
    X = hv_w.transform(asr) + hv_c.transform(titles)
    F_text = TruncatedSVD(n_components=128, random_state=0).fit_transform(X).astype(np.float32)
    log(f"text SVD done: {F_text.shape}")

    # --- META (npz key F_meta): root cat one-hot + top-50 cat one-hot + fans decile
    root = vmeta["root_id"].fillna(-1).astype(int)
    F_root = pd.get_dummies(root, prefix="rt").values.astype(np.float32)
    cat = vmeta["category_id"].fillna(-1).astype(int)
    top_cat = cat.value_counts().index[:50]
    F_cat = pd.get_dummies(cat.where(cat.isin(top_cat), -2), prefix="ct").values.astype(np.float32)
    fans = vmeta["author_fans_count"].fillna(0).values.astype(float)
    fdec = pd.qcut(np.argsort(np.argsort(fans)).astype(float), 10, labels=False).astype(int)
    F_fans = np.eye(10, dtype=np.float32)[fdec]
    F_meta = np.concatenate([F_root, F_cat, F_fans], axis=1)

    # matching keys: category (as first_tag), duration decile, popularity decile
    first_tag = pd.Categorical(cat).codes.astype(np.int64)
    dur = vmeta["duration"].fillna(vmeta["duration"].median()).values
    ddec = pd.qcut(np.argsort(np.argsort(dur)).astype(float), 10, labels=False).astype(int)
    pop = df.groupby("video_id").size().reindex(vids).fillna(0).values
    pdec = pd.qcut(np.argsort(np.argsort(pop)).astype(float), 10, labels=False).astype(int)

    vid2row = {v: r for r, v in enumerate(vids)}
    df["vrow"] = df.video_id.map(vid2row)
    u_ids = sorted(df.user_id.unique())
    u2row = {u: r for r, u in enumerate(u_ids)}
    df["urow"] = df.user_id.map(u2row)

    np.savez_compressed(
        os.path.join(WORK, "features.npz"),
        F_tag=F_vis, F_music=F_text, F_meta=F_meta,
        first_tag=first_tag, ddec=np.asarray(ddec, dtype=int), pdec=pdec)
    df[["urow", "vrow", "time_ms", "wr", "env"]].to_parquet(os.path.join(WORK, "log.parquet"))
    json.dump({"n_users": len(u_ids), "n_videos": nv,
               "dims": {"tag": F_vis.shape[1], "music": F_text.shape[1], "meta": F_meta.shape[1]},
               "channel_names": {"tag": "visual", "music": "text", "meta": "meta"}},
              open(os.path.join(WORK, "meta.json"), "w"))
    log("prep done.", json.load(open(os.path.join(WORK, "meta.json"))))


if __name__ == "__main__":
    main()
