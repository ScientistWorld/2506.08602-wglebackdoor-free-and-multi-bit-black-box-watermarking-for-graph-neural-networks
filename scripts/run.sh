#!/bin/bash
# Default job: reproduce the reference end to end (paper method + no-watermark baseline, then the
# train and hidden-test evaluators). The hardening checks of iteration 11 are rerun with
#   bash redteam/hardening/run_checks.sh && python redteam/hardening/summarize.py
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
