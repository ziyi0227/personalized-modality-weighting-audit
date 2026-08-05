#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert MicroLens-100k to crossfit-disagree pipeline format.

Input ():
  MicroLens-100k_pairs.csv                     -- user, item, timestamp
  MicroLens-100k_image_features_CLIPRN50.npy   -- (19738, 1024) image features
  MicroLens-100k_title_en_text_features_BgeM3.npy -- (19738, 1024) text features

Output (work_microlens/):
  features.npz   -- image: (N_items, 1024), text: (N_items, 1024)
  log.parquet    -- user_id, item_id, watch_ratio (binary 1.0 = positive interaction)
  meta.json      -- n_users, n_items, modalities, dims

Notes:
  - MicroLens items/users are 1-indexed; we remap to 0-indexed.
  - No explicit watch_ratio; treat every interaction as watch_ratio=1.0.
  - We use ALL interactions as training signal (no train/val/test split needed
    for the audit -- the pipeline builds its own BPR splits internally).
"""
import os, json
import numpy as np
import pandas as pd

RAW  = os.environ.get("MICROLENS_RAW", "")
OUT  = os.environ.get("MICROLENS_OUT", "./work_microlens")
os.makedirs(OUT, exist_ok=True)

# ---------- interactions ----------
df = pd.read_csv(os.path.join(RAW, "MicroLens-100k_pairs.csv"))
print(f"raw interactions: {len(df)}")

# remap to 0-based
users = sorted(df["user"].unique())
items = sorted(df["item"].unique())
u2id  = {u: i for i, u in enumerate(users)}
i2id  = {v: i for i, v in enumerate(items)}
n_users, n_items = len(users), len(items)
print(f"users={n_users}  items={n_items}")

df["user_id"]     = df["user"].map(u2id)
df["item_id"]     = df["item"].map(i2id)
df["watch_ratio"] = 1.0

log = df[["user_id", "item_id", "watch_ratio"]].drop_duplicates(["user_id", "item_id"])
print(f"log rows (deduped): {len(log)}")
log.to_parquet(os.path.join(OUT, "log.parquet"), index=False)

# ---------- features ----------
# MicroLens features are (n_items, dim), 1-indexed item IDs -> row = item_id - 1
img_raw  = np.load(os.path.join(RAW, "MicroLens-100k_image_features_CLIPRN50.npy"))
text_raw = np.load(os.path.join(RAW, "MicroLens-100k_title_en_text_features_BgeM3.npy"))
print(f"image_feat: {img_raw.shape}  text_feat: {text_raw.shape}")

img_out  = np.zeros((n_items, img_raw.shape[1]),  dtype=np.float32)
text_out = np.zeros((n_items, text_raw.shape[1]), dtype=np.float32)
for orig_id, new_id in i2id.items():
    row = orig_id - 1  # 1-indexed -> 0-indexed
    if 0 <= row < len(img_raw):
        img_out[new_id]  = img_raw[row]
        text_out[new_id] = text_raw[row]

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
print("PREP_MICROLENS_DONE")
