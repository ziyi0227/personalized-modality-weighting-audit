# Is Personalized Modality Weighting Actually Personalized?

**A Controlled Audit of Personalization Claims in Multimodal Recommenders**

Accepted to the **AAAI-27 Main Technical Track**.

[arXiv](https://arxiv.org/abs/2608.05655) · [CRC result map](docs/RESULTS.md) · [Protocol](docs/PROTOCOL.md) · [Run instructions](docs/RUNNING_CRC.md)

This repository audits the contribution of per-user modality weights using two
paired contrasts: **real−GM** measures utility beyond a trained shared mixture;
**real−shuf** measures dependence on the frozen user–weight assignment. GM
retains collaborative personalization and user-conditioned modality scores.

Across the controlled heads and datasets, the two contrasts can disagree.
For example, KuaiRand ATT loses 4.64 percentage points of PairAcc when weights
are exchanged, while scoring 0.69 points below GM. Reporting both comparisons
separates binding dependence from additional recommendation utility. Decoupled
heads examine shared-representation coupling; signal implants test sensitivity
to a known user-specific mechanism.

[![Figure 1. Audit overview: different weights, recommendation utility, frozen weight swaps, and a KuaiRand positive control.](figs/crc2027/figure1.png)](figs/crc2027/figure1.pdf)

**Figure 1. Audit overview.** [Vector PDF](figs/crc2027/figure1.pdf) · [Editable source](figs/crc2027/figure1.drawio)

## Verify the released results

No dataset download or training is needed for these checks:

```bash
python -m pip install -r requirements-analysis.txt
python scripts/verify_crc2027.py
python scripts/summarize_crc_additions.py
```

The verifier checks all 99 numerical cells and significance marks in CRC Tables
2–4, reaggregates 14 extension contrasts from 66 saved job results and 600
shuffle evaluations, and checks preservation of the 45 original result files.
Outputs go to `build/crc2027/`. The saved job metrics support scalar statistical
verification; checkpoints and per-example predictions are not bundled.

## Code and results

| Component | Location |
|---|---|
| Shared MF backbone and six controlled weight heads | `stage5.py` |
| Original main results (unchanged) | `results/phase3_*`, `results/work_*` |
| Complete MGCN audit, 16 fits | `experiments/crc2027/mgcn`, `results/crc2027/mgcn` |
| Joint N/H/Z calibration, 30 fits | `experiments/crc2027/implant`, `results/crc2027/implant` |
| Standard-normalization LightGCN, 20 fits | `experiments/crc2027/lightgcn`, `results/crc2027/lightgcn` |
| Added archived dose, GMc and permutation checks | `results/crc2027/legacy_additions` |
| Final Figures 1–3 and editable overview | `figs/crc2027/` |
| Current plotters | `scripts/render_figure2.py`, `scripts/render_figure3.py` |
| Earlier exploratory pipeline | `stage1.py`–`stage4.py` |

The six heads are four controlled parameterizations and two decoupled variants;
`GUIDER` in code is called **LRG** in the paper. The complete MGCN check is a
separate original-architecture experiment. See [PROTOCOL.md](docs/PROTOCOL.md)
for head definitions, data splits, metrics, sampled-ranking behavior and
statistical families, and [RESULTS.md](docs/RESULTS.md) for exact source paths.

## Reproduce experiments and figures

<table>
  <tr>
    <th width="50%">Figure 2. Utility and binding dependence</th>
    <th width="50%">Figure 3. Decoupling and signal implants</th>
  </tr>
  <tr>
    <td valign="top"><a href="figs/crc2027/figure2.pdf"><img src="figs/crc2027/figure2.png" width="420" alt="Figure 2: utility gap real minus GM versus identifiability gap real minus shuffle, normalized by content gain."></a></td>
    <td valign="top"><a href="figs/crc2027/figure3.pdf"><img src="figs/crc2027/figure3.png" width="420" alt="Figure 3: coupled and decoupled gates on TSV and KuaiRand; TSV signal-implant recovery and shuffle sensitivity."></a></td>
  </tr>
</table>

Click any figure to open its final vector PDF.

Download datasets through their original distributions; local preparation is
outlined in [data/](data). Use separate output directories for new runs. The
main audit consumes `features.npz`, `log.parquet` and `meta.json`:

```bash
CF_WORK=/path/to/prepared_tsv python stage5.py --seed 0 --epochs 15
python scripts/render_figure2.py
python scripts/render_figure3.py
```

Use the [CRC run instructions](docs/RUNNING_CRC.md) for explicit data paths,
GPU selection, preflight checks and the fixed extension matrices. MGCN uses
the [author implementation](https://github.com/demonph10/MGCN) at commit
`c187ee85b68a3275c97ce730361940db11690072`; our hooks and compatibility patch
are provided without vendoring the upstream source.

## Version history

`arxiv-v1-code` preserves the previous public commit
`9d90f82be8a0933bc4cb7828626328278fbff636`, including the original code and
results. The CRC update adds separate directories. Root `stage5.py` receives
an input-loading fallback correction and revised explanatory text; model,
loss and main evaluation protocol are unchanged.

The old root `stage5_lgcn.py` and three-seed results are retained for provenance;
the CRC standard-normalization check is under `experiments/crc2027/lightgcn`.
Old `make_figs.py`, `gen_tables.py` and `agg_supp.py` retain their v1 numbering.
The original A40 and extension RTX 5090 environments are recorded separately
in [PROTOCOL.md](docs/PROTOCOL.md). No training was rerun for this release.

## Citation

The accepted title appears above. The currently public arXiv v1 retains its
original title below; an updated arXiv version is separate from this code release.

```bibtex
@misc{zheng2026personalized,
  title = {Is Personalized Modality Weighting Actually Personalized? A Controlled Audit of Per-User Weighting Claims in Multimodal Recommenders},
  author = {Zheng, Jingyuan and Zhang, Xin and Gu, Yang and Wang, Dongjing and Wang, Yuxiang and Shen, Xudong and Zhang, Haiping and Li, Youhuizi and Yu, Dongjin},
  year = {2026},
  eprint = {2608.05655},
  archivePrefix = {arXiv},
  primaryClass = {cs.IR}
}
```

## License

Our code is released under the [MIT License](LICENSE). Datasets and separately
obtained upstream implementations remain subject to their own distribution terms.
