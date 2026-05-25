#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${1:-data/HyKo2-VIS}"
OUTPUT_DIR="${2:-outputs/pbrnet_hyko2}"
CONFIG="configs/pbrnet_hyko2.yaml"

echo "Dataset: ${DATA_ROOT}"
echo "Output:  ${OUTPUT_DIR}"
echo "Config:  ${CONFIG}"
echo "Connect this wrapper to your HS3-Bench/HyperSeg training entrypoint."
