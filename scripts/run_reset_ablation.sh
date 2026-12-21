#!/usr/bin/env bash
set -euo pipefail

# Resetting ablation: VRADAM with Option A (reset=1) vs Option B (reset=0)

for task in "CovType Log_Reg" "CovType FFN" "MNIST CNN"; do
  read -r dataset model <<< "$task"
  for reset in 1 0; do
    for seed in 1 2 3; do
      python train.py --optimizer VRADAM --dataset "$dataset" --model "$model" \
        --lr 0.01 --lr_decay exp --exp_decay_rate 0.8 --num_epoch 15 \
        --inner_size 1 --inner_loop_per_epoch 1 --reset "$reset" --seed "$seed" --eval_test
    done
  done
done
