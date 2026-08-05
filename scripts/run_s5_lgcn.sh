#!/bin/bash
# LightGCN backbone robustness check: BPR/GM/ATT/MWN x 3 seeds on TSV
cd .
export CF_WORK=./work_tsv
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=python
pick_gpu(){
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' '
}
run_retry(){
  name=$1; shift
  for att in $(seq 1 8); do
    G=$(pick_gpu)
    echo "=== $name attempt $att on GPU $G $(date) ==="
    CUDA_VISIBLE_DEVICES=$G "$@" && { echo "${name}_OK $(date)"; return 0; }
    echo "$name attempt $att FAILED, retry 60s"; sleep 60
  done
  echo "${name}_GAVEUP $(date)"; return 1
}
for s in 0 1 2; do
  run_retry LGCN_SEED$s $PY stage5_lgcn.py --seed $s --heads BPR,GM,ATT,MWN
done
echo "STAGE5_LGCN_DONE $(date)"
