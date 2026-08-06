# Is Personalized Modality Weighting Actually Personalized?

**A Controlled Audit of Per-User Weighting Claims in Multimodal Recommenders**

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

Official code for the paper. We audit whether **per-user modality weighting** in
multimodal recommenders buys anything over a single **global** modality weight,
using two paired contrasts. Short answer: across six implementations, three
short-video corpora, and a cross-domain e-commerce corpus, making the modality
weight per-user adds no consistent utility, even when the weight looks strongly
user-identifiable.

<p align="center">
  <img src="figs/highlight.png" width="100%" alt="Audit overview: users receive different learned weights, yet per-user weights do not improve recommendation over a single global weight; the same shared user embedding drives both recommendation and the apparent identifiability.">
</p>

## Key idea: two contrasts, not one

Every weighting head is judged by two paired contrasts on a shared backbone:

- **real − GM** (*utility*): does the per-user weight beat a single **g**lobal
  **m**odality weight? This is the question that actually matters.
- **real − shuf** (*identifiability*): with the trained head **frozen**, permute
  the user→weight binding at **evaluation time only**. A gap here means the
  binding is detectable, not that it helps.

The paper's central finding is that these **dissociate**: a head can be strongly
identifiable (large real − shuf) while losing to the global weight (negative
real − GM). Reporting only the shuffle control certifies identifiability, not
utility.

## Requirements

```bash
pip install -r requirements.txt   # numpy, scipy, torch, matplotlib
```

Reproducing the tables and figures from shipped results needs **no GPU**.
Training from scratch used Python 3.11, PyTorch 2.12.1 (CUDA 13.0), a single
NVIDIA A40 (44 GB).

## Reproduce the paper (no GPU)

Per-seed result JSONs for every table and figure ship under `results/`, so the
paper numbers reproduce directly:

```bash
python gen_tables.py     # Tables 1/2/3 (LaTeX), 4 corpora, paired t + BH-FDR
python make_figs.py      # Figure 1 (dissociation) + Figure 2 (decouple + dose) -> figs/
python agg_supp.py       # Appendix: LightGCN backbone, MicroLens/Amazon-Baby dose, GMc
```

Mapping of paper objects to scripts and result directories:

| Paper object | Script | Result directory |
|---|---|---|
| Table 1 content gain (GM − BPR) | `gen_tables.py` | `results/phase3_{tsv,27k_prewGMc,microlens,amazon_baby}_backup/` |
| Table 2 utility (real − GM) | `gen_tables.py` | same |
| Table 3 identifiability (real − shuf) | `gen_tables.py` | same |
| Figure 1 dissociation (18 points) | `make_figs.py` | `results/phase3_tsv_backup/`, `results/work_27k/`, `results/phase3_microlens_backup/`, `results/phase3_amazon_baby_backup/` |
| Figure 2a decoupled gates | `make_figs.py` | same |
| Figure 2b TSV dose-response | `make_figs.py` | `results/work_tsv/stage5_seed0_implant*.json` |
| Appendix LightGCN robustness | `agg_supp.py` | `results/phase3_lgcn_tsv_backup/` |
| Appendix MicroLens/Amazon-Baby dose | `agg_supp.py` | `results/phase3_{microlens,amazon_baby}_dose_backup/` |
| Appendix GMc (MicroLens) | `agg_supp.py` | `results/phase3_microlens_gmc_backup/` |

Cold-start deciles live in each per-seed JSON's `decile_acc` field; aggregate any
corpus with `CF_WORK=./results/phase3_tsv_backup python stage5_agg.py`.

> **Naming note:** `GUIDER` in the code and JSON files is **LRG** in the paper.

## Data

We do not redistribute raw datasets. Each corpus has a one-line download note
under `data/` plus a preprocessing script:

| Corpus | Download note | Preprocessing |
|---|---|---|
| Tsinghua ShortVideo | `data/download_tsv.md` | `data/preprocess/prep_tsv.py` |
| KuaiRand-27K | `data/download_kuairand.md` | `stage1.py` |
| MicroLens-100K | `data/download_microlens.md` | `data/preprocess/prep_microlens.py` |
| Amazon-Baby | `data/download_amazon_baby.md` | `data/preprocess/prep_amazon_baby.py` |

**Leakage discipline:** `duration` / `watch_ratio` are mechanically coupled and
never enter any modality channel; `duration` is used only as a donor-matching key.
Each user's time-ordered history is split into train/val/test thirds.

## Train from scratch (GPU)

```bash
export CF_WORK=./work_tsv        # after running the preprocessing script
python stage5.py --seed 0 --heads BPR,GM,PUM,ATT,MWN,GUIDER,ATTd,MWNd --gmc
python stage5.py --seed 0 --heads PUM --implant 0.5      # synthetic signal implant
python stage5_lgcn.py --seed 0 --heads BPR,GM,ATT,MWN    # LightGCN backbone
```

Batch scripts for the full seed sweeps are in `scripts/`.

## Implementation notes (please read before judging the heads)

1. Per-user head outputs are **zero-initialized**: every head equals GM at step 0,
   so any gap is learned, not an initialization artifact.
2. The modality term is a **bounded** gate: cosine similarity times a single
   global learned scale (not per-user), so it cannot overwhelm the collaborative
   signal.
3. Shuffle is **evaluation-time only** on the frozen head; a trainable permutation
   would be absorbed and make real / shuf bitwise identical.
4. Five seeds {0..4} for the main audits (three for LightGCN); paired t-tests
   across seeds; Benjamini–Hochberg FDR across the six heads within each column.

## Citation

<!-- TODO(arXiv): 拿到 arXiv 编号后补全 eprint 字段 + 上方 badge 链接 -->
```bibtex
@misc{zheng2026personalized,
  title  = {Is Personalized Modality Weighting Actually Personalized? A Controlled Audit of Per-User Weighting Claims in Multimodal Recommenders},
  author = {Zheng, Jingyuan and Zhang, Xin and Gu, Yang and Wang, Dongjing and Wang, Yuxiang and Shen, Xudong and Zhang, Haiping and Li, Youhuizi and Yu, Dongjin},
  year   = {2026},
  eprint = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR}
}
```

## License

Released under the [MIT License](LICENSE).
