#!/usr/bin/env bash
set -Eeuo pipefail

# Wall-clock-paced 2-FPS real-time streaming benchmark.
# Runs one independent causal stream per GPU with --paced-input and --efficiency-profile.
#
# Usage:
#   MODEL=checkpoints/Qwen/Qwen3-VL-8B-Instruct \
#   STREAMINGBENCH_ROOT=data/StreamingBench \
#   GPU_IDS=0,1,2,3 \
#   OUTPUT_DIR=outputs/efficiency_paced_2fps \
#   bash scripts/efficiency/run_paced_2fps.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
STREAMINGBENCH_ROOT="${STREAMINGBENCH_ROOT:?Set STREAMINGBENCH_ROOT to StreamingBench directory}"
if [[ -z "${MANIFEST+x}" && -f "${STREAMINGBENCH_ROOT}/streamingbench_realtime.json" ]]; then
  MANIFEST="${STREAMINGBENCH_ROOT}/streamingbench_realtime.json"
fi
MANIFEST="${MANIFEST:-}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/efficiency_paced_2fps}"
QUESTION_IDS="${QUESTION_IDS:-}"

FPS="${FPS:-2}"
B="${B:-72}"
K="${K:-24}"
W="${W:-32}"
M_KV="${M_KV:-4096}"
MAX_PIXELS="${MAX_PIXELS:-357376}"
DECODE_MAX_PIXELS="${DECODE_MAX_PIXELS:-552960}"

EXTRA_ARGS=()
if [[ -n "${MANIFEST}" ]]; then
  EXTRA_ARGS+=(--manifest "${MANIFEST}")
fi
if [[ -n "${QUESTION_IDS}" ]]; then
  # shellcheck disable=SC2206
  QID_ARR=(${QUESTION_IDS})
  EXTRA_ARGS+=(--question-ids "${QID_ARR[@]}")
fi

IFS=',' read -r -a GPUS <<< "${GPU_IDS}"
NUM_SHARDS="${#GPUS[@]}"
mkdir -p "${OUTPUT_DIR}/logs"

PIDS=()
for ((SHARD=0; SHARD<NUM_SHARDS; SHARD++)); do
  GPU="${GPUS[$SHARD]}"
  SHARD_TAG=$(printf "%02dof%02d" "${SHARD}" "${NUM_SHARDS}")
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" -u -m streamingretake.streamingbench_eval \
    --model "${MODEL}" \
    --streamingbench-root "${STREAMINGBENCH_ROOT}" \
    "${EXTRA_ARGS[@]}" \
    --tracks real \
    --fps "${FPS}" \
    --average-visual-tokens "${B}" \
    --average-kv-tokens "${K}" \
    --recent-window "${W}" \
    --kv-capacity "${M_KV}" \
    --max-pixels "${MAX_PIXELS}" \
    --decode-max-pixels "${DECODE_MAX_PIXELS}" \
    --max-new-tokens 16 \
    --prefetch-frames 8 \
    --shard-strategy balanced_context \
    --num-shards "${NUM_SHARDS}" \
    --shard-id "${SHARD}" \
    --device cuda:0 \
    --efficiency-profile \
    --paced-input \
    --paced-input-speed 1.0 \
    --output "${OUTPUT_DIR}/paced_shard_${SHARD_TAG}.json" \
    > "${OUTPUT_DIR}/logs/paced_shard_${SHARD_TAG}.log" 2>&1 &
  PIDS+=($!)
done

for PID in "${PIDS[@]}"; do
  wait "${PID}"
done

echo "Completed wall-clock-paced 2-FPS benchmark. Results and *_paced_trace.json saved under ${OUTPUT_DIR}."
