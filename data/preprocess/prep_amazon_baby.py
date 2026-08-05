#!/usr/bin/env python3
"""
Convert FREEDOM-preprocessed Amazon-Baby to crossfit-disagree pipeline format.

Input ():
  baby.inter         -- userID \t itemID \t rating \t timestamp \t x_label
  image_feat.npy     -- (n_items, img_dim)  0-indexed by internal itemID
  text_feat.npy      -- (n_items, txt_dim)  0-indexed by internal itemID

Output (work_amazon_baby/):
  features.npz  image:(N_items, img_dim)  text:(N_items, txt_dim)
  log.parquet   user_id, item_id, watch_ratio=1.0
  meta.json
"""
import os, json
import numpy as np
import pandas as pd

RAW = os.environ.get("AMAZON_RAW", "")
OUT = os.environ.get("AMAZON_OUT", "./work_amazon_baby")
MIN_USER_INTER = 10   # filter sparse users (baby is 5-core; keep flexibility)
os.makedirs(OUT, exist_ok=True)

# ---------- interactions ----------
inter_path = os.path.join(RAW, "baby.inter")
df = pd.read_csv(inter_path, sep="\t")
print(f"columns: {list(df.columns)}")
# standardize column names
df.columns = [c.strip() for c in df.columns]
user_col = [c for c in df.columns if "user" in c.lower()][0]
item_col  = [c for c in df.columns if "item" in c.lower()][0]
ts_col    = [c for c in df.columns if "time" in c.lower()]
ts_col    = ts_col[0] if ts_col else None

print(f"raw rows: {len(df)}  cols: {list(df.columns)}")
df = df[[user_col, item_col] + ([ts_col] if ts_col else [])].copy()
df.columns = ["user_orig", "item_orig"] + (["ts"] if ts_col else [])
df = df.dropna(subset=["user_orig", "item_orig"])
df["user_orig"] = df["user_orig"].astype(int)
df["item_orig"] = df["item_orig"].astype(int)

# filter low-activity users
uc = df["user_orig"].value_counts()
active_users = set(uc[uc >= MIN_USER_INTER].index)
df = df[df["user_orig"].isin(active_users)]
print(f"after user filter (>={MIN_USER_INTER}): {len(df)} rows, {df['user_orig'].nunique()} users")

# deduplicate
df = df.drop_duplicates(["user_orig", "item_orig"])

# remap
users = sorted(df["user_orig"].unique())
items = sorted(df["item_orig"].unique())
u2id  = {u: i for i, u in enumerate(users)}
i2id  = {v: i for i, v in enumerate(items)}
n_users, n_items = len(users), len(items)
print(f"users={n_users}  items={n_items}  interactions={len(df)}")

df["user_id"]     = df["user_orig"].map(u2id)
df["item_id"]     = df["item_orig"].map(i2id)
df["watch_ratio"] = 1.0

log = df[["user_id", "item_id", "watch_ratio"]]
log.to_parquet(os.path.join(OUT, "log.parquet"), index=False)
print(f"log.parquet written ({len(log)} rows)")

# ---------- features ----------
img_raw  = np.load(os.path.join(RAW, "image_feat.npy")).astype(np.float32)
text_raw = np.load(os.path.join(RAW, "text_feat.npy")).astype(np.float32)
print(f"image_feat raw: {img_raw.shape}  text_feat raw: {text_raw.shape}")

img_out  = np.zeros((n_items, img_raw.shape[1]),  dtype=np.float32)
text_out = np.zeros((n_items, text_raw.shape[1]), dtype=np.float32)
for orig_id, new_id in i2id.items():
    if orig_id < len(img_raw):
        img_out[new_id]  = img_raw[orig_id]
        text_out[new_id] = text_raw[orig_id]

# L2 normalize (consistent with TSV/MicroLens)
from numpy.linalg import norm
img_norms  = norm(img_out,  axis=1, keepdims=True).clip(min=1e-8)
text_norms = norm(text_out, axis=1, keepdims=True).clip(min=1e-8)
img_out  /= img_norms
text_out /= text_norms

np.savez(os.path.join(OUT, "features.npz"), image=img_out, text=text_out)
print(f"features.npz: image={img_out.shape}  text={text_out.shape}")

# ---------- meta ----------
meta = {
    "n_users": n_users,
    "n_items": n_items,
    "modalities": ["image", "text"],
    "dims": {"image": int(img_out.shape[1]), "text": int(text_out.shape[1])}
}
with open(os.path.join(OUT, "meta.json"), "w") as f:
    json.dump(meta, f, indent=2)
print("meta.json:", meta)
print("PREP_AMAZON_BABY_DONE")
