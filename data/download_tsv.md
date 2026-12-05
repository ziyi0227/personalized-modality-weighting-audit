# Tsinghua ShortVideo (TSV)
Request/download per the dataset's official release (Zhang et al., short-video
watch-ratio logs with video content features). Place the raw logs under a local
directory and run `data/preprocess/prep_tsv.py` (see header for expected inputs)
to produce `features.npz`, `log.parquet`, `meta.json` in `./work_tsv`.
Filter: users with >=30 exposures (4,648 retained users; 4,099 with training pairs). Modalities: 256-d visual,
128-d text (ASR+title, truncated SVD), metadata (category + author popularity).

Training uses environments 0+1; testing uses environment 2. The legacy feature
keys tag/music/meta correspond to visual/text/metadata here. See
[the protocol](../docs/PROTOCOL.md) for pair and ranking evaluation details.
