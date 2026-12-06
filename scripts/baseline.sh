#!/bin/bash
# Baseline `original_gat`: no watermark (50 unmodified copies of the original model, same key
# rule as the reference). Writes outputs/original_gat/.
#
# Usage:
#   bash scripts/baseline.sh [--output-dir outputs/<name>]
set -euo pipefail
cd /home/user
python baseline/no_watermark.py "$@"
