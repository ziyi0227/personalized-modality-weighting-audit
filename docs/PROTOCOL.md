# Protocol and result provenance

## Two contrasts

`real−GM` compares a per-user mixture with a trained shared mixture on the same
backbone. GM retains user embeddings and user-conditioned modality scores.
`real−shuf` compares a frozen head with within-activity-group exchanges of its
user-weight assignments. The recipient user's scoring representation stays fixed.
Report both contrasts on the same metric; binding dependence alone does not
establish utility beyond GM. `GM−BPR` measures the content gain used as the
normalization denominator in Figures 2–3.

PUM, ATT, MWN and LRG are four controlled weight parameterizations; ATTd and MWNd
give the gate an independent user embedding. The code name `GUIDER` maps to LRG.
These heads are not implementations of six complete published recommenders.
MWN here is a user-embedding MLP, not the original Meta-Weight-Net sample-weighting
system. Uniform initial mixture weights do not imply identical initial full
scores. With only two or three modalities, rank 8 is not an effective low-rank
constraint. The separate MGCN check retains the author's forward and loss.

## Main experiment data and evaluation

Training concatenates environments 0 and 1; environment 2 is held out. This is
approximately the first two thirds of each user's sequence for TSV/KuaiRand,
and 80% for MicroLens/Baby. TSV has 4,648 retained users, of whom 4,099 have
training pairs. KuaiRand uses standard-policy logs. TSV and KuaiRand use
watch-ratio pairs within the prescribed time window; MicroLens and Baby use
binary observed/unobserved comparisons. The legacy feature keys `tag/music/meta`
name input slots: TSV's first two slots contain visual and text features.

PairAcc counts strict score inequalities. Label ties are excluded by pair
construction; predicted ties receive zero credit. Main sampled-ranking results
use 99 uniformly drawn candidates with replacement. The original sampler does
not filter historical positives, the target item, or duplicate draws. This
protocol remains unchanged so the released results remain interpretable under
their actual evaluation. MGCN instead uses full-item ranking, masking training
positives. Activity deciles describe observed activity, not an unseen-user
cold-start evaluation.

Main tables use five training seeds and paired t tests. Table 2 uses raw p values;
Table 3 applies BH across six heads within each dataset/metric column; Table 4
applies BH across six heads within each dataset. A non-significant result is not
an equivalence result. The source directories are listed in [RESULTS.md](RESULTS.md).

## CRC extensions

* **MGCN:** six validation-only fits (two arms × three contrastive-loss values),
  then ten formal fits (two arms × five seeds), with 20 frozen permutations per
  real-arm fit. Both arms selected 0.001 using validation Recall@20 at the author's
  four-decimal precision. The shared arm adds 130 parameters. The Baby input is
  the released FREEDOM package; byte identity with the MGCN author's download
  was not established. Four paired tests form one BH family.
* **Joint implant calibration:** N (natural directions), H (fixed user-specific
  driver) and Z (shared generating mixture) use the same retained pair pool.
  There is one fixed generated instance and five training seeds, with GM/PUM
  in every condition: 30 fits and 300 permutations. Six paired tests form one
  BH family. Driver recovery AUROC refers to users with training pairs. The
  positive control establishes sensitivity to this constructed mechanism.
* **Standard LightGCN:** the corrected symmetric normalization counts each
  endpoint degree once. The original pair-winner multigraph and remaining
  settings are retained. BPR/GM/ATT/MWN × five seeds gives 20 fits and 200
  permutations. Four paired tests form one BH family. The historical root
  `stage5_lgcn.py` and its three-seed results remain available as the old version;
  use `experiments/crc2027/lightgcn` for the standard-normalization check.

The earlier dose curves use one training seed per strength per corpus. Their
implant strength is the probability of orienting a pair according to the
assigned modality. Figure 1 shows KuaiRand; Figure 3(b) shows TSV. Recovery uses
training users and a binary comparison of the first two modalities.

## Environment and preservation

The original main runs used Python 3.11.15 on A40; the root `requirements.txt`
records that environment. The October extensions used Python 3.10.20,
PyTorch 2.11.0+cu128, NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3, PyArrow 24.0.0
and Matplotlib 3.10.9 on RTX 5090. MGCN also requires its upstream dependencies,
including PyYAML and lmdb. These are separate environments; cross-version
bitwise identity is not claimed. CPU-only saved-result verification requires
NumPy and SciPy and does not import PyTorch.

Tag `arxiv-v1-code` preserves commit `9d90f82be8a0933bc4cb7828626328278fbff636`.
`legacy_manifest.json` records hashes of its 73 tracked files. The CRC update
preserves all 45 original result JSON files and adds new paths. In root
`stage5.py`, the only executable change fixes eager evaluation of a missing-key
fallback when loading features; the model, losses and sampler are unchanged.

`original_*` manifests and completion reports record the October runs. Private
machine paths are redacted, while scientific values and source hashes are
retained. They describe validation performed then, including saved-prediction
checks. The public package contains job metrics, not checkpoints or per-example
predictions. `verify_crc2027.py` independently recomputes the released scalar
statistics and does not claim to replay those prediction checks.
