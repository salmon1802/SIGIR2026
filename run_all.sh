#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

EXPERIMENTS=(
    SSR_Large_Criteo
    SSR_Large_Avazu
    SSR_Large_KDD12
)
GPU_IDS=(0 1 2)
PIDS=()

cd "$PROJECT_DIR"

for INDEX in "${!EXPERIMENTS[@]}"; do
    EXPERIMENT_ID="${EXPERIMENTS[$INDEX]}"
    GPU_ID="${GPU_IDS[$INDEX]}"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting ${EXPERIMENT_ID} on GPU ${GPU_ID}"
    "$PYTHON_BIN" -u run_expid.py \
        --config ./config/ \
        --expid "$EXPERIMENT_ID" \
        --gpu "$GPU_ID" &
    PIDS+=("$!")
done

EXIT_CODE=0
for INDEX in "${!PIDS[@]}"; do
    if wait "${PIDS[$INDEX]}"; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${EXPERIMENTS[$INDEX]} completed"
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${EXPERIMENTS[$INDEX]} failed" >&2
        EXIT_CODE=1
    fi
done

if (( EXIT_CODE == 0 )); then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] All SSR experiments completed"
fi
exit "$EXIT_CODE"
