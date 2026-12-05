# Running the CRC extensions

Saved-result verification runs without datasets or a GPU:

```bash
python -m pip install -r requirements-analysis.txt
python scripts/verify_crc2027.py
python scripts/summarize_crc_additions.py
python scripts/render_figure2.py
python scripts/render_figure3.py
```

Training uses a Linux CUDA environment and the preprocessed data described in
[PROTOCOL.md](PROTOCOL.md). Each experiment is staged into a **new directory
outside this repository**. The staging helper refuses existing destinations.
No training starts during preparation, and archived results are never used as
an output directory. `--copy-only` stages code without preprocessing.

For the implant and standard LightGCN experiments, `--data-dir` points to the
TSV `features.npz`, `log.parquet` and `meta.json` directory:

```bash
python scripts/prepare_crc_run.py implant --data-dir /path/to/work_tsv --run-dir /path/to/new_implant
python /path/to/new_implant/experiment.py preflight --gpu 0
CRC_GPUS=0,1 python /path/to/new_implant/schedule.py

python scripts/prepare_crc_run.py lightgcn --data-dir /path/to/work_tsv --run-dir /path/to/new_lightgcn
python /path/to/new_lightgcn/experiment.py preflight --gpu 0
CRC_GPUS=0,1 python /path/to/new_lightgcn/schedule.py
```

The explicit queue command runs the fixed matrix (30 implant or 20 LightGCN
fits). It requires a successful local preflight and two distinct GPUs. A single
job can instead be run with `experiment.py run --gpu 0 --arm ... --seed ...`
(implant also takes `--condition N|H|Z`). Do not combine individual jobs with
the full queue in the same directory; it refuses completed-job overwrites.

For MGCN, obtain the author's checkout separately and select the recorded commit:

```bash
git clone https://github.com/demonph10/MGCN.git /path/to/mgcn_author
git -C /path/to/mgcn_author checkout c187ee85b68a3275c97ce730361940db11690072
python scripts/prepare_crc_run.py mgcn --data-dir /path/to/baby --mgcn-checkout /path/to/mgcn_author --run-dir /path/to/new_mgcn
python /path/to/new_mgcn/audit.py preflight --gpu 0
CRC_GPUS=0,1 python /path/to/new_mgcn/schedule.py
```

The Baby directory contains `baby.inter`, `image_feat.npy`, `text_feat.npy` from
the released FREEDOM package. MGCN uses that package directly, not the filtered
MF Baby preprocessing. The staging helper verifies upstream source hashes;
preparation applies the recorded compatibility substitutions. The queue selects
the contrastive coefficient on validation data before five formal seeds per arm.

We distribute our hooks and compatibility patch, with a fixed upstream commit
and file hashes; the author's source is not included under this repository's
MIT license. See the [author repository](https://github.com/demonph10/MGCN).
The `portability/` diffs document changes from the recorded October runners:
explicit data locations, explicit GPU selection, and removal of server-only
historical archive requirements. Training and evaluation functions are retained.
Recorded private data-directory names in the portability diffs are replaced
with descriptive placeholders; the diffs document the edits rather than serving
as patches against an undistributed private runner tree.

The December release was checked locally using saved metrics, CPU smoke checks
and code/path checks. The full GPU training matrix was completed in October;
it was not rerun for this packaging update.
