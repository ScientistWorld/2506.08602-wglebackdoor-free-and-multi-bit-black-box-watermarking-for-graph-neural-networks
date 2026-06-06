#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: < 10 MB
# Estimated disk usage after extraction: < 25 MB
#
# This script writes to workspace-local paths so a fresh clone can be
# prepared without relying on machine-local caches.

set -euo pipefail

cd "$(dirname "$0")/.."

RAW_DIR="data/downloads/planetoid/cora/raw"
mkdir -p "$RAW_DIR"

BASE_URL="https://raw.githubusercontent.com/kimiyoung/planetoid/master/data"
for suffix in x tx allx y ty ally graph test.index; do
  target="$RAW_DIR/ind.cora.$suffix"
  if [ ! -e "$target" ]; then
    wget -O "$target" "$BASE_URL/ind.cora.$suffix"
  fi
done
