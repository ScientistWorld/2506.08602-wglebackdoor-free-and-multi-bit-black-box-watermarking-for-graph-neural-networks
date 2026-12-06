#!/bin/bash
# TEMPORARY (red-team iteration): run every red-team check/shortcut, then the summary.
# Restored to the gym's own run.sh with git at the end of the iteration.
set -euo pipefail
cd /home/user
bash redteam/run_all.sh
