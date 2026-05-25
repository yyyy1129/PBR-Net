#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT="${1:-checkpoints/pbrnet_hyko2.pth}"
DATA_ROOT="${2:-data/HyKo2-VIS}"
CONFIG="configs/pbrnet_hyko2.yaml"

echo "Checkpoint: ${CHECKPOINT}"
echo "Dataset:    ${DATA_ROOT}"
echo "Config:     ${CONFIG}"
echo "Connect this wrapper to your evaluation entrypoint."
