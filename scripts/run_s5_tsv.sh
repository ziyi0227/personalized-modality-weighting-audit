#!/bin/bash
# Phase-1 AUDIT: M3CSR-style user-modality-strength module + within-decile shuffle
# control, 5 seeds on Tsinghua ShortVideo (work_tsv), then aggregate + paired t.
# Assumes stage1 prep already produced work_tsv/{features.npz,log.parquet,meta.json}.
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
  for att in $(seq 1 10); do
    G=$(pick_gpu)
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $G | tr -d ' ')
    echo "=== $name attempt $att on GPU $G (free ${FREE}MiB) $(date) ==="
    CUDA_VISIBLE_DEVICES=$G $PY "$@" && { echo "${name}_OK $(date)"; return 0; }
    echo "$name attempt $att FAILED, retry in 90s $(date)"
    sleep 90
  done
  echo "${name}_GAVEUP $(date)"; return 1
}
for s in 0 1 2 3 4; do
  run_retry S5_SEED$s stage5.py --seed $s
done
$PY stage5_agg.py && echo AGG_OK
echo "STAGE5_TSV_DONE $(date)"
