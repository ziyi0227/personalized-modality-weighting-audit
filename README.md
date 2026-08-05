# Is Personalized Modality Weighting Actually Personalized? — Code & Data

Official code and data-processing harness for the paper
**"Is Personalized Modality Weighting Actually Personalized? A Controlled Audit of Per-User Weighting Claims in Multimodal Recommenders."**

<!-- TODO(arXiv): 拿到 arXiv 编号后填入下面一行，删除本注释 -->
> Paper: arXiv:XXXX.XXXXX &nbsp;·&nbsp; Authors: Jingyuan Zheng, Xin Zhang, Yang Gu, Dongjing Wang, Yuxiang Wang, Xudong Shen, Haiping Zhang, Youhuizi Li, Dongjin Yu

If you use this code, please cite the paper (see [Citation](#8-citation)).

## 1. What this is

An audit harness that asks whether **per-user modality weighting** buys anything
over a single **global** modality weight. A shared collaborative backbone (matrix
factorization; a LightGCN variant is provided as a robustness check) carries a
bounded modality term, on top of which we mount six per-user weighting heads
(PUM, ATT, MWN, LRG [`GUIDER` in code], ATT_d, MWN_d) and two baselines (BPR;
GM = single global learned mixture). Every head is judged by two controls:

- **real − GM** (utility): does per-user weighting beat one global weight vector?
- **real − shuf** (identifiability): with the trained head **frozen**, permute
  user→weight bindings within activity deciles at **evaluation time only**,
  averaged over `n_perm` draws. Never permuted during training.

Auxiliary probes: capacity-matched global gate (`--gmc`), cold-start decile
slices, synthetic signal implants (`--implant`), and the LightGCN backbone.

## 2. Environment

Python 3.11, PyTorch 2.12.1 (CUDA 13.0), single NVIDIA A40 (44 GB).
`pip install -r requirements.txt`. Per-seed runtime: TSV/MicroLens/Amazon-Baby
under ~30 min, KuaiRand-27K ~50 min, LightGCN ~5 min.

## 3. Data

We do not redistribute raw datasets. Each corpus has a short download note under
`data/`, plus the preprocessing script producing `features.npz` / `log.parquet`
/ `meta.json` in a work directory:

| Corpus | Download note | Preprocessing | Users |
|---|---|---|---|
| Tsinghua ShortVideo | `data/download_tsv.md` | `data/preprocess/prep_tsv.py` | 4,099 (>=30 exposures) |
| KuaiRand-27K | `data/download_kuairand.md` | `stage1.py` | 27,285 |
| MicroLens-100K | `data/download_microlens.md` | `data/preprocess/prep_microlens.py` | — |
| Amazon-Baby (FREEDOM) | `data/download_amazon_baby.md` | `data/preprocess/prep_amazon_baby.py` | 4,382 (>=10) |

**Leakage discipline**: `duration`/`watch_ratio` are mechanically coupled and
never enter any modality channel; `duration` is used only as a donor-matching key.
Splits: each user's time-ordered history is cut into train/val/test thirds.

## 4. Reproduce the paper

Per-seed result JSONs for the main tables and figures ship with the package
(original directory names kept so scripts run unmodified from the package root).
**No GPU needed** for reproduction:

```bash
python gen_tables.py     # Tables 1/2/3, 4 corpora, paired t + BH-FDR
python make_figs.py      # Figure 1 (dissociation) + Figure 2 (decouple + dose)
python agg_supp.py       # Appendix: LightGCN backbone, ML/AB dose, ML GMc
CF_WORK=./phase3_tsv_backup python stage5_agg.py   # aggregation incl. cold-start deciles
```

Mapping of paper objects to scripts and inputs:

| Object | Script | Inputs |
|---|---|---|
| Table 1 content gain (GM−BPR) | `gen_tables.py` | `phase3_tsv_backup/`, `phase3_27k_prewGMc_backup/`, `phase3_microlens_backup/`, `phase3_amazon_baby_backup/` |
| Table 2 utility (real−GM) | `gen_tables.py` | same |
| Table 3 identifiability (real−shuf) | `gen_tables.py` | same |
| Figure 1 dissociation (18 pts) | `make_figs.py` | `phase3_tsv_backup/`, `work_27k/`, `phase3_microlens_backup/`, `phase3_amazon_baby_backup/` |
| Figure 2a decoupled gates | `make_figs.py` | same |
| Figure 2b TSV dose-response | `make_figs.py` | `work_tsv/stage5_seed0_implant*.json` |
| Appendix LightGCN robustness | `agg_supp.py` | `phase3_lgcn_tsv_backup/` |
| Appendix ML/AB dose | `agg_supp.py` | `phase3_microlens_dose_backup/`, `phase3_amazon_baby_dose_backup/` |
| Appendix GMc (MicroLens) | `agg_supp.py` | `phase3_microlens_gmc_backup/` |

`GUIDER` in code/JSON = **LRG** in the paper. The 27K GMc-inclusive per-seed runs
are in `work_27k/`. Cold-start deciles are the `decile_acc` fields inside each
per-seed JSON; point `CF_WORK` at any corpus backup dir to aggregate them.

## 5. Train from scratch (GPU)

```bash
export CF_WORK=./work_tsv        # after running the preprocessing script
python stage5.py --seed 0 --heads BPR,GM,PUM,ATT,MWN,GUIDER,ATTd,MWNd --gmc
python stage5.py --seed 0 --heads PUM --implant 0.5      # signal implant
python stage5_lgcn.py --seed 0 --heads BPR,GM,ATT,MWN    # LightGCN backbone
```

Representative batch scripts are in `scripts/` (`run_s5_tsv.sh`,
`run_s5_lgcn.sh`, `run_quick_supp.sh`). CLI: `--seed --heads --gmc --n_perm
--implant`.

## 6. Implementation notes (please read before judging the heads)

1. Per-user head outputs are **zero-initialized**: every head equals GM at step 0,
   so any gap is learned, not an initialization artifact.
2. The modality term is a **bounded** gate: cosine similarity times a single
   global learned scale (not per-user), so it cannot overwhelm the collaborative
   signal.
3. Shuffle is **evaluation-time only** on the frozen head; a trainable permutation
   would be absorbed and make real/shuf bitwise identical.
4. 5 seeds {0..4} for main audits (3 for LightGCN); paired t-tests across seeds;
   BH-FDR across the 6 heads within each column.

## 7. License

MIT (see `LICENSE`).

## 8. Citation

<!-- TODO(arXiv): 拿到 arXiv 编号后补全 eprint 字段 -->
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
