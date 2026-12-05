# MicroLens-100K
Public micro-video dataset (MicroLens). Download interactions plus released
visual/text features, then run `data/preprocess/prep_microlens.py` to produce
`features.npz`, `log.parquet`, `meta.json` in `./work_microlens`.

Training uses environments 0+1 (80% of the sequence), and testing uses
environment 2. Pair labels are binary observed/unobserved comparisons, not
watch-ratio labels. See [the protocol](../docs/PROTOCOL.md).
