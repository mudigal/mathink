#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$(dirname "$0")/../data"
cd "$(dirname "$0")/../data"

URL=https://storage.googleapis.com/mathwriting_data
for f in mathwriting-2024-excerpt.tgz mathwriting-2024.tgz; do
  [ -f "$f" ] || curl -fO "$URL/$f"     # download only if missing
done
[ -d mathwriting-2024 ] || tar --no-same-owner -xzf mathwriting-2024.tgz
echo "Data ready."
