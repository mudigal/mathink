#!/usr/bin/env bash
# Usage: ./scripts/sft_run.sh NAME N_TRAIN [LORA_RANK] [extra train args...]
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; NTRAIN="$2"; RANK="${3:-16}"; shift $(( $# < 3 ? $# : 3 ))

uv run python scripts/train_sft.py --n-train "$NTRAIN" --lora-r "$RANK" --out "checkpoints/$NAME" "$@"
uv run python scripts/merge_lora.py "checkpoints/$NAME"
./scripts/baseline_gpu.sh "checkpoints/$NAME/merged" manifests/dev_1k.jsonl