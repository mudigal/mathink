#!/usr/bin/env bash
# Usage: ./scripts/baseline_gpu.sh Qwen/Qwen2.5-VL-3B-Instruct [manifest] [workers]
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="$1"
MANIFEST="${2:-manifests/test_1k.jsonl}"
PORT=8000
WORKERS="${3:-16}"             # parallel requests; vLLM batches them on the GPU
LOG="vllm_$(echo "$MODEL" | tr '/' '_').log"

echo "Starting vLLM for $MODEL (log: $LOG)"
vllm serve "$MODEL" --port $PORT --max-model-len 4096 > "$LOG" 2>&1 &
VLLM_PID=$!
trap 'echo "Stopping vLLM"; kill $VLLM_PID 2>/dev/null || true' EXIT   # always clean up

# wait up to 20 minutes for the model to download and load
for i in $(seq 1 120); do
  if curl -sf http://localhost:$PORT/v1/models > /dev/null; then echo "vLLM ready"; break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM crashed:"; tail -30 "$LOG"; exit 1; fi
  sleep 10
done
curl -sf http://localhost:$PORT/v1/models > /dev/null || { echo "Timed out"; tail -30 "$LOG"; exit 1; }

uv run python -m mathink.evaluate --model openai-compat \
  --model-id "$MODEL" --base-url http://localhost:$PORT/v1 \
  --manifest "$MANIFEST" --workers "$WORKERS"