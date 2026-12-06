#!/bin/bash
# Run the paper's method (WGLE, S.T.A.): writes the submission directory outputs/wgle_sta/
# (key_edges.npy + models/wm_000..049.pt). Extra arguments are passed to the method script.
#
# Usage:
#   bash scripts/method.sh [--output-dir outputs/<name>] [method options]
set -euo pipefail
cd /home/user
python method/wgle_sta_cora.py "$@"
