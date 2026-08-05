# Tsinghua ShortVideo (TSV)
Request/download per the dataset's official release (Zhang et al., short-video
watch-ratio logs with video content features). Place the raw logs under a local
directory and run `data/preprocess/prep_tsv.py` (see header for expected inputs)
to produce `features.npz`, `log.parquet`, `meta.json` in `./work_tsv`.
Filter: users with >=30 exposures (4,099 users). Modalities: 256-d visual,
128-d text (ASR+title, truncated SVD), metadata (category + author popularity).
