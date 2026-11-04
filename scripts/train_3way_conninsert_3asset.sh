#!/usr/bin/env bash
# Stage-2 3-way training from the 2-class ElectricWires checkpoint, uniform class
# weights. Control and treatment differ only in --data-dir.
# Usage: scripts/train_3way_conninsert_3asset.sh <gpu> <tag> <data-dir> [extra flags...]
set -euo pipefail
GPU="${1:?gpu}"; TAG="${2:?tag}"; DATA="${3:?data dir}"; shift 3
cd /workspace/kiat_crefle
source env/bin/activate
OUT="results/connector_insertion/exp_3asset/${TAG}"
mkdir -p "$OUT"
RESUME=()
[ -f "$OUT/last_resume.txt" ] && RESUME=(--resume "$(cat "$OUT/last_resume.txt")")
CUDA_VISIBLE_DEVICES="$GPU" python -u src/train_rgb_only_sota.py \
  --single-gpu --num-classes 3 --class-weights 1,1,1 --dlo-weight 6.0 \
  --data-dir "$DATA" --backbone nvidia/mit-b5 \
  --init-checkpoint results/qn_backbone_3way/recon/qn_best_model_hf4.pth \
  --epochs 20 --batch-size 8 --lr 6e-5 --weight-decay 0.01 --warmup-epochs 5 \
  --eval-every 2 --log-every 20 --ckpt-every 5 --grad-clip 1.0 --seed 1234 \
  --select-metric miou --results-dir "$OUT" "${RESUME[@]}" "$@" \
  2>&1 | tee -a "$OUT/train.log"
