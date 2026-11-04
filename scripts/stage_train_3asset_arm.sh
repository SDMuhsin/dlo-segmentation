#!/usr/bin/env bash
# Wait for a render to finish, stage + re-encode it, then train.
# Usage: scripts/stage_train_3asset_arm.sh <control|treatment> <gpu> <render_root> <name>
set -euo pipefail
ARM="$1"; GPU="$2"; RENDER="$3"; NAME="$4"
cd /workspace/kiat_crefle
until grep -q "wall_seconds" "$RENDER/metadata.json" 2>/dev/null; do sleep 60; done
sleep 30
EXTRA=()
[ "$ARM" = treatment ] && EXTRA=(--include-zoom)
./env/bin/python src/prepare_dformer_data.py --src-root "$RENDER" \
  --dst-root "data/dformer_dataset_${NAME}_raw" --clean "${EXTRA[@]}"
./env/bin/python src/reencode_labels_3way.py --src "data/dformer_dataset_${NAME}_raw" \
  --dst "data/dformer_dataset_${NAME}"
wc -l "data/dformer_dataset_${NAME}"/{train,test}.txt
scripts/train_3way_conninsert_3asset.sh "$GPU" "$ARM" "data/dformer_dataset_${NAME}"
