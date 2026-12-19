#!/usr/bin/env bash
# Usage: [MATHINK_RENDER=h256] ./scripts/sft_run.sh NAME N_TRAIN [LORA_RANK] [extra train args...]
# Trains, merges, and evaluates on dev_1k drawn with the same render profile.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="$1"; NTRAIN="$2"; RANK="${3:-16}"; shift $(( $# < 3 ? $# : 3 ))
PROFILE="${MATHINK_RENDER:-h128}"
DEV=$(uv run python -c "from mathink import render; print(render.manifest('dev_1k', '$PROFILE'))")
[ -f "$DEV" ] || { echo "Missing $DEV: run  uv run python scripts/build_manifests.py --render $PROFILE"; exit 1; }

uv run python scripts/train_sft.py --n-train "$NTRAIN" --lora-r "$RANK" --render "$PROFILE" --out "checkpoints/$NAME" "$@"
uv run python scripts/merge_lora.py "checkpoints/$NAME"
./scripts/baseline_gpu.sh "checkpoints/$NAME/merged" "$DEV"
