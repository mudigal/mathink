#!/usr/bin/env bash
set -euo pipefail                      # stop on the first error
cd "$(dirname "$0")/.."                # always run from the repo root

uv sync                                # install exact versions from uv.lock
mkdir -p data results manifests
echo "Setup done."
