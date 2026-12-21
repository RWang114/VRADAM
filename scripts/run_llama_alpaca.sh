#!/usr/bin/env bash
set -euo pipefail

# Llama-7B LoRA Fine-Tuning on Alpaca (OnlineVRADAM vs ADAM)

DATA_PATH="${DATA_PATH:-alpaca_data_cleaned.json}"
MODEL_NAME="${MODEL_NAME:-linhvu/decapoda-research-llama-7b-hf}"

# Online VRADAM across seeds
for seed in 1 2 3 4 5; do
  python finetune_llama.py \
    --optimizer OnlineVRADAM \
    --data_path "$DATA_PATH" \
    --model_pretrained_name "$MODEL_NAME" \
    --micro_batch_size 8 \
    --batch_size 128 \
    --lr 3e-4 \
    --epochs 1 \
    --inner_size 1000 \
    --inner_lr_gamma 1.0 \
    --scheduler_mode batch \
    --output_dir "lora-alpaca-ovradam-seed${seed}" \
    --ID 1 \
    --seed "$seed"
done

# ADAM baseline across seeds
for seed in 1 2 3 4 5; do
  python finetune_llama.py \
    --optimizer ADAM \
    --data_path "$DATA_PATH" \
    --model_pretrained_name "$MODEL_NAME" \
    --micro_batch_size 8 \
    --batch_size 128 \
    --lr 3e-4 \
    --epochs 1 \
    --scheduler_mode batch \
    --output_dir "lora-alpaca-adam-seed${seed}" \
    --ID 1 \
    --seed "$seed"
done
