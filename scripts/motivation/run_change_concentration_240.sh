#!/usr/bin/env bash
set -Eeuo pipefail

# Run the 240-video visual-change concentration study across four video sources.
# Usage:
#   MODEL=checkpoints/Qwen/Qwen3-VL-8B-Instruct \
#   BENCHMARK_ROOT=data \
#   OUTPUT_DIR=outputs/motivation/change_concentration_240 \
#   bash scripts/motivation/run_change_concentration_240.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
BENCHMARK_ROOT="${BENCHMARK_ROOT:-${ROOT_DIR}/data}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/motivation/change_concentration_240}"
GPU_ID="${GPU_ID:-0}"
PER_SOURCE="${PER_SOURCE:-60}"
MAX_SECONDS="${MAX_SECONDS:-900}"

mkdir -p "${OUTPUT_DIR}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON}" "${ROOT_DIR}/scripts/motivation/run_change_concentration_240.py" \
  --model "${MODEL}" \
  --benchmark-root "${BENCHMARK_ROOT}" \
  --per-source "${PER_SOURCE}" \
  --max-seconds "${MAX_SECONDS}" \
  --output "${OUTPUT_DIR}"

"${PYTHON}" "${ROOT_DIR}/scripts/motivation/aggregate_change_concentration_240.py" "${OUTPUT_DIR}"
