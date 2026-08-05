#!/bin/bash
# Supplementary experiments: MicroLens dose + Amazon dose + MicroLens GMc
cd .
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

# ---- P0-2: MicroLens dose-response (PUM, 1 seed, 4 alpha) ----
export CF_WORK=./work_microlens
for a in 0.25 0.5 0.75 1.0; do
  run_retry ML_DOSE_A$a $PY stage5.py --seed 0 --heads PUM --implant $a
done
echo "ML_DOSE_DONE $(date)"

# ---- Amazon dose-response (PUM, 1 seed, 4 alpha) ----
export CF_WORK=./work_amazon_baby
for a in 0.25 0.5 0.75 1.0; do
  run_retry AB_DOSE_A$a $PY stage5.py --seed 0 --heads PUM --implant $a
done
echo "AB_DOSE_DONE $(date)"

# ---- P1-6: MicroLens GMc (6-head superset + gmc, 5 seeds) ----
export CF_WORK=./work_microlens
for s in 0 1 2 3 4; do
  run_retry ML_GMC_SEED$s $PY stage5.py --seed $s --heads PUM,ATT,MWN,GUIDER,ATTd,MWNd --gmc
done
echo "ML_GMC_DONE $(date)"
echo "ALL_QUICK_SUPP_DONE $(date)"
