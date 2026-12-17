#!/usr/bin/env bash
set -Eeuo pipefail

# Run the 32-video Write / Retain / Read lifecycle motivation study.
# Usage:
#   MODEL=checkpoints/Qwen/Qwen3-VL-8B-Instruct \
#   STREAMINGBENCH_ROOT=data/StreamingBench \
#   VIDEOMME_ROOT=data/Video-MME \
#   OUTPUT_DIR=outputs/motivation \
#   bash scripts/motivation/run_preliminary_32videos.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
MODEL_LABEL="${MODEL_LABEL:-qwen3vl8b}"
STREAMINGBENCH_ROOT="${STREAMINGBENCH_ROOT:?Set STREAMINGBENCH_ROOT to StreamingBench directory}"
VIDEOMME_ROOT="${VIDEOMME_ROOT:?Set VIDEOMME_ROOT to Video-MME directory}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/motivation}"
GPU_ID="${GPU_ID:-0}"
PROMPT_REGISTRY="${ROOT_DIR}/assets/motivation_query_prompts.json"
MANIFEST="${OUTPUT_DIR}/unlabeled_video_manifest.json"

mkdir -p "${OUTPUT_DIR}"

echo "[1/4] Building deterministic 32-video unlabeled manifest..."
"${PYTHON}" -m streamingretake.lifecycle_analysis build-manifest \
  --streaming-root "${STREAMINGBENCH_ROOT}" \
  --videomme-root "${VIDEOMME_ROOT}" \
  --output "${MANIFEST}"

echo "[2/4] Collecting Write & Retain visual-change / non-redundancy metrics..."
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON}" -m streamingretake.progressive_information collect \
  --manifest "${MANIFEST}" \
  --prompt-registry "${PROMPT_REGISTRY}" \
  --model "${MODEL}" \
  --model-label "${MODEL_LABEL}" \
  --device cuda:0 \
  --physical-gpu-id "${GPU_ID}" \
  --output "${OUTPUT_DIR}/progressive_${MODEL_LABEL}.json"

echo "[3/4] Collecting behavioral Read influence metrics..."
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON}" -m streamingretake.behavioral_read \
  --manifest "${MANIFEST}" \
  --prompt-registry "${PROMPT_REGISTRY}" \
  --model "${MODEL}" \
  --model-label "${MODEL_LABEL}" \
  --device cuda:0 \
  --physical-gpu-id "${GPU_ID}" \
  --output "${OUTPUT_DIR}/behavioral_read_${MODEL_LABEL}.json"

echo "[4/4] Done. Raw outputs saved under ${OUTPUT_DIR}."
echo "Use scripts/motivation/analyze_progressive_information.py and scripts/motivation/analyze_behavioral_read_budget.py to aggregate & plot."
