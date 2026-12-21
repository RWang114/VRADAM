# VRADAM: Variance Reduced Adam & Online VRADAM

Official implementation for **Divergence Results and Convergence of a Variance Reduced Version of ADAM**.

**Paper:** [arXiv:2210.05607](https://arxiv.org/abs/2210.05607)

## Overview

VRADAM integrates SVRG-style snapshot gradient variance reduction with Adam's adaptive moment estimates. To avoid full-gradient passes on large-scale problems (such as LLM fine-tuning), Online VRADAM replaces the full snapshot gradient with an incrementally updated running average of mini-batch snapshot gradients.

This repository provides:
- **Optimizers** (`optimizers.py`):
  - `VRADAM` (alias `VRADAM_k`): Supports both offline VRADAM (`set_u(full_grad)`) and Online VRADAM (`update_u(batch_grad)` + inner-loop `shrinkage`), plus moment state resetting (`reset_states()`).
  - `SnapshotOptimizer` (alias `SVRG_Snapshot`): Tracks snapshot model weights and gradients.
  - Baselines: PyTorch `Adam` / `AdamW` and `SGD`.
- **Classification Training & Evaluation** (`train.py`, `models.py`, `datasets.py`):
  - Datasets: `CovType`, `MNIST`, `NI` (NSL-KDD), `CIFAR-10`, `CIFAR10_Emb`.
  - Models: `Log_Reg`, `FFN`, `FFN_4layers`, `FFN_withbndropout`, `CNN`, `ResNet18`, `ResNet50`.
- **Llama-7B Alpaca LoRA Fine-Tuning** (`finetune_llama.py`):
  - 8-bit LoRA fine-tuning comparing `OnlineVRADAM`, `ADAM`, and `SGD` with periodic validation loss evaluation.
- **Synthetic Divergent Example** (`diverge_example.py`):
  - Monte Carlo simulation on the strongly convex $\mathrm{OP}(\delta)$ example showing ADAM divergence vs. VRADAM convergence.

## Usage

Install dependencies:
```bash
pip install -r requirements.txt
```

Run experiments via bash scripts:
```bash
# Classification benchmark sweep (e.g., Logistic Regression on CovType, CNN on MNIST)
bash scripts/run_classification.sh CovType Log_Reg
bash scripts/run_classification.sh CovType FFN
bash scripts/run_classification.sh MNIST Log_Reg
bash scripts/run_classification.sh MNIST CNN

# Reset vs. No-Reset ablation (Option A vs. Option B)
bash scripts/run_reset_ablation.sh

# Llama-7B fine-tuning on Alpaca
DATA_PATH=alpaca_data_cleaned.json bash scripts/run_llama_alpaca.sh

# Synthetic OP(delta) divergent example
bash scripts/run_diverge_example.sh
```
