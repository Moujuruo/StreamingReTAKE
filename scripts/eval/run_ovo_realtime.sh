#!/usr/bin/env bash
set -Eeuo pipefail

# Evaluate StreamingReTAKE on OVO-Bench Real-Time at 2 FPS.
# Usage:
#   MODEL=Qwen/Qwen3-VL-8B-Instruct \
#   OVO_ROOT=data/OVO-Bench \
#   GPU_IDS=0,1,2,3 \
#   OUTPUT_DIR=outputs/ovo_realtime_2fps \
#   bash scripts/eval/run_ovo_realtime.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
OVO_ROOT="${OVO_ROOT:?Set OVO_ROOT to OVO-Bench directory}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
WORKERS_PER_GPU="${WORKERS_PER_GPU:-2}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/ovo_realtime_2fps}"
TASKS="${TASKS:-STU OJR ATR ACR OCR FPD}"

FPS="${FPS:-2}"
B="${B:-72}"
K="${K:-24}"
W="${W:-32}"
M_KV="${M_KV:-4096}"
MAX_PIXELS="${MAX_PIXELS:-357376}"
DECODE_MAX_PIXELS="${DECODE_MAX_PIXELS:-552960}"

IFS=',' read -r -a GPUS <<< "${GPU_IDS}"
NUM_SHARDS=$(( ${#GPUS[@]} * WORKERS_PER_GPU ))
mkdir -p "${OUTPUT_DIR}/logs"

PIDS=()
SHARD=0
for GPU in "${GPUS[@]}"; do
  for ((SLOT=0; SLOT<WORKERS_PER_GPU; SLOT++)); do
    SHARD_TAG=$(printf "%02dof%02d" "${SHARD}" "${NUM_SHARDS}")
    CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" -u -m streamingretake.ovo \
      --model "${MODEL}" \
      --ovo-root "${OVO_ROOT}" \
      --tasks ${TASKS} \
      --fps "${FPS}" \
      --average-visual-tokens "${B}" \
      --average-kv-tokens "${K}" \
      --recent-window "${W}" \
      --kv-capacity "${M_KV}" \
      --max-pixels "${MAX_PIXELS}" \
      --decode-max-pixels "${DECODE_MAX_PIXELS}" \
      --max-new-tokens 16 \
      --prefetch-frames 8 \
      --num-shards "${NUM_SHARDS}" \
      --shard-id "${SHARD}" \
      --device cuda:0 \
      --resume \
      --output "${OUTPUT_DIR}/shard_${SHARD_TAG}.json" \
      > "${OUTPUT_DIR}/logs/shard_${SHARD_TAG}.log" 2>&1 &
    PIDS+=($!)
    SHARD=$((SHARD + 1))
  done
done

for PID in "${PIDS[@]}"; do
  wait "${PID}"
done

"${PYTHON}" -m streamingretake.score "${OUTPUT_DIR}"/shard_*.json | tee "${OUTPUT_DIR}/score.txt"
