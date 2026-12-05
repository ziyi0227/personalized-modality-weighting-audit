# CRC result and figure map

| Manuscript item | Saved source | Public entry |
|---|---|---|
| Table 1: weight parameterizations | `stage5.py` | Head mapping in PROTOCOL.md |
| Tables 2–4: three short-video corpora | `results/phase3_tsv_backup`, `phase3_27k_prewGMc_backup`, `phase3_microlens_backup` | `scripts/verify_crc2027.py` (99 cells and stars) |
| Cross-domain Baby | `results/phase3_amazon_baby_backup` | Original `gen_tables.py` includes AB |
| Figure 1: audit overview | KuaiRand main results and `results/crc2027/legacy_additions/work_dose27k` | `figs/crc2027/figure1.drawio`, `figure1.pdf` |
| Figure 2: utility vs binding | `figs/agg_summary.json`, original five-seed results | `scripts/render_figure2.py`, `figs/crc2027/figure2.pdf` |
| Figure 3: decoupling and TSV dose | `figs/agg_summary.json`, `results/work_tsv` implant files | `scripts/render_figure3.py`, `figs/crc2027/figure3.pdf` |
| Complete MGCN check | `results/crc2027/mgcn` | `experiments/crc2027/mgcn` |
| Joint N/H/Z positive control | `results/crc2027/implant` | `experiments/crc2027/implant` |
| Standard LightGCN check (five seeds) | `results/crc2027/lightgcn` | `experiments/crc2027/lightgcn` |
| Original LightGCN (three seeds) | `results/phase3_lgcn_tsv_backup` | Root `stage5_lgcn.py`; historical normalization |
| TSV capacity-matched GMc | `results/crc2027/legacy_additions/work_tsv` | Saved five seeds |
| KuaiRand / MicroLens GMc | `results/work_27k`, `results/phase3_microlens_gmc_backup` | Saved five seeds |
| 20-permutation sensitivity | `results/crc2027/legacy_additions/work_nperm` | Saved three seeds |
| Other dose checks | `results/phase3_microlens_dose_backup`, `results/phase3_amazon_baby_dose_backup` | Saved four strengths |

The CRC PDFs are exact copies of the final manuscript assets. Figure 1 is editable
in diagrams.net. Its images are embedded in the drawio source. Figure 2/3 scripts
write into `build/crc2027/figures` by default, preserving the publication exports.
The scripts preserve the finalized geometry and data; PDF serialization and font
handling can differ by local renderer. Publication PDFs use outlined fonts.
The README displays `figs/crc2027/figure1.png` through `figure3.png`, rendered
directly from these final PDFs at 240 dpi. Each preview links to its vector PDF.

The historical `make_figs.py` and `agg_supp.py` remain for the v1 workflow.
Their figure/table numbers and three-seed LightGCN section refer to that release.
Use the CRC paths above for the accepted paper. In particular, the main KuaiRand
tables use `phase3_27k_prewGMc_backup`, not the later GMc-inclusive `work_27k` run.
