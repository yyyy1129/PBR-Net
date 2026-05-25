#!/usr/bin/env bash
set -euo pipefail

CHECKPOINT="${1:-checkpoints/pbrnet_hsidrive.pth}"
DATA_ROOT="${2:-data/HSI-Drive}"
CONFIG="configs/pbrnet_hsidrive.yaml"

echo "Checkpoint: ${CHECKPOINT}"
echo "Dataset:    ${DATA_ROOT}"
echo "Config:     ${CONFIG}"
echo "Connect this wrapper to your evaluation entrypoint."
