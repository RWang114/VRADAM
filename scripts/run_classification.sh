#!/usr/bin/env bash
set -euo pipefail

# Classification benchmark grid search across VRADAM, OnlineVRADAM, ADAM, and SGD.
# Datasets: CovType, MNIST, NI (NSL-KDD), CIFAR-10, CIFAR10_Emb
# Models:   Log_Reg, FFN, CNN, ResNet18

DATASET="${1:-CovType}"
MODEL="${2:-Log_Reg}"
SEEDS="${SEEDS:-1 2 3}"
LRS=(0.05 0.01 0.005 0.001 0.0005)
DECAY_RATES=(0.95 0.8 0.6)

# 1) Offline VRADAM (15 epochs; r = m*b/N in {0.5, 1, 2, 4})
for seed in $SEEDS; do
  exp_id=1
  for inner_cfg in "1 2" "1 1" "2 1" "4 1"; do
    read -r inner_size inner_loop_per_epoch <<< "$inner_cfg"
    for lr in "${LRS[@]}"; do
      python train.py --exp_ID "$exp_id" --optimizer VRADAM --dataset "$DATASET" --model "$MODEL" \
        --lr "$lr" --lr_decay invprop --num_epoch 15 --weight_decay 0 \
        --inner_size "$inner_size" --inner_loop_per_epoch "$inner_loop_per_epoch" \
        --reset 1 --seed "$seed" --eval_test
      exp_id=$((exp_id + 1))

      for gamma in "${DECAY_RATES[@]}"; do
        python train.py --exp_ID "$exp_id" --optimizer VRADAM --dataset "$DATASET" --model "$MODEL" \
          --lr "$lr" --lr_decay exp --exp_decay_rate "$gamma" --num_epoch 15 --weight_decay 0 \
          --inner_size "$inner_size" --inner_loop_per_epoch "$inner_loop_per_epoch" \
          --reset 1 --seed "$seed" --eval_test
        exp_id=$((exp_id + 1))
      done
    done
  done
done

# 2) Online VRADAM (15 epochs)
for seed in $SEEDS; do
  exp_id=1
  for inner_cfg in "1 2" "1 1" "2 1" "4 1"; do
    read -r inner_size inner_loop_per_epoch <<< "$inner_cfg"
    for lr in "${LRS[@]}"; do
      python train.py --exp_ID "$exp_id" --optimizer OnlineVRADAM --dataset "$DATASET" --model "$MODEL" \
        --lr "$lr" --lr_decay invprop --num_epoch 15 --weight_decay 0 \
        --inner_size "$inner_size" --inner_loop_per_epoch "$inner_loop_per_epoch" \
        --inner_lr_gamma 1.0 --reset 1 --seed "$seed" --eval_test
      exp_id=$((exp_id + 1))

      for gamma in "${DECAY_RATES[@]}"; do
        python train.py --exp_ID "$exp_id" --optimizer OnlineVRADAM --dataset "$DATASET" --model "$MODEL" \
          --lr "$lr" --lr_decay exp --exp_decay_rate "$gamma" --num_epoch 15 --weight_decay 0 \
          --inner_size "$inner_size" --inner_loop_per_epoch "$inner_loop_per_epoch" \
          --inner_lr_gamma 1.0 --reset 1 --seed "$seed" --eval_test
        exp_id=$((exp_id + 1))
      done
    done
  done
done

# 3) Baselines: ADAM and SGD (50 epochs)
for opt in ADAM SGD; do
  for seed in $SEEDS; do
    exp_id=1
    for lr in "${LRS[@]}"; do
      python train.py --exp_ID "$exp_id" --optimizer "$opt" --dataset "$DATASET" --model "$MODEL" \
        --lr "$lr" --lr_decay invprop --num_epoch 50 --weight_decay 0 --seed "$seed" --eval_test
      exp_id=$((exp_id + 1))

      for gamma in "${DECAY_RATES[@]}"; do
        python train.py --exp_ID "$exp_id" --optimizer "$opt" --dataset "$DATASET" --model "$MODEL" \
          --lr "$lr" --lr_decay exp --exp_decay_rate "$gamma" --num_epoch 50 --weight_decay 0 --seed "$seed" --eval_test
        exp_id=$((exp_id + 1))
      done
    done
  done
done
