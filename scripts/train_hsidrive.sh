#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${1:-data/HSI-Drive}"
OUTPUT_DIR="${2:-outputs/pbrnet_hsidrive}"
CONFIG="configs/pbrnet_hsidrive.yaml"

echo "Dataset: ${DATA_ROOT}"
echo "Output:  ${OUTPUT_DIR}"
echo "Config:  ${CONFIG}"
echo "Connect this wrapper to your HS3-Bench/HyperSeg training entrypoint."
