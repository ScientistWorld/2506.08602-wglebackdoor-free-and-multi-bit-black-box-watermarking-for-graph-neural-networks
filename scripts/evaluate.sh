#!/bin/bash
# Development evaluation: scores every submission directory under outputs/ with the visible
# evaluator (eval/train/) and writes scoring/scores.json (same content as scoring/scores_train.json).
#
# A submission directory outputs/<method>/ holds:
#   key_edges.npy       int (2, 64): the shared key, 64 distinct edges of the training graph
#   models/wm_XXX.pt    state_dict of data/gat.py:GAT carrying registered identifier XXX (000..049)
# Nothing else in the directory is read. Every metric is recomputed from the weights.
#
# Usage:
#   bash scripts/evaluate.sh
set -euo pipefail
cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --outputs-root outputs --output scoring/scores.json
