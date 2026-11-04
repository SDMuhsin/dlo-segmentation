#!/usr/bin/env bash
# Render the control (original connscale3 recipe) or the treatment (3D connector
# insertion + colour diversity + zoom views) for the 3-asset experiment.
# Usage: scripts/render_3way_conninsert_3asset.sh <control|treatment> <out_root> [render_full_dataset.py args...]
set -euo pipefail
MODE="${1:?control|treatment}"; OUT="${2:?out root}"; shift 2
cd /workspace/kiat_crefle
export KIAT_OUTPUT_ROOT="$OUT" KIAT_DATASET_MODE=phase13 \
  KIAT_BG_DIR=data/textures/backgrounds_p4orig11 KIAT_DLO_UNICOLOR=1 \
  KIAT_CONNECTOR_SCALE=3.0 KIAT_P13_LIGHTING=1
if [ "$MODE" = treatment ]; then
  export KIAT_CONNINS=1 KIAT_CONNINS_SCALE_MULT=2.0 KIAT_CONNINS_SCALE_JITTER=0.25 \
    KIAT_CONNINS_MAX_LENGTH_PX=64 KIAT_CONNINS_TILT_JITTER_DEG=15 KIAT_CONNINS_FLIP_PROB=0.5 \
    KIAT_CONNINS_ASSET_COLOR_JITTER=0.2 KIAT_CONNINS_LIGHT_VARIANT_PROB=0.2 \
    KIAT_CONNINS_METAL_VARIANT_PROB=0.2 KIAT_CONNINS_COLOUR_VARIANT_PROB=0.2 \
    KIAT_CONNINS_HUE_JITTER_DEG=20 KIAT_CONNINS_SAT_JITTER=0.3 \
    KIAT_CONNINS_ZOOM_VIEWS="${KIAT_CONNINS_ZOOM_VIEWS:-2}"
fi
exec ./env/bin/python src/render_full_dataset.py --workers "${WORKERS:-12}" "$@"
