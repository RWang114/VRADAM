#!/usr/bin/env bash
set -euo pipefail

# Strongly convex divergent example OP(delta=10): ADAM vs VRADAM
python diverge_example.py --delta 10 --alpha 1 --w0 -100 --trial_len 10000 --num_trial 1000
python diverge_example.py --delta 10 --alpha 1 --w0 -80  --trial_len 10000 --num_trial 1000
