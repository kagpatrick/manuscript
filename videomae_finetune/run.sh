#!/usr/bin/env bash
# Run main.py with the published hyperparameters.
# Activate the right Python env before running this.
set -euo pipefail

python main.py \
  --data_path        ./data \
  --excel_path       ./data/labels.xlsx \
  --pretrained_path  ./model_zoo/vit_b_k710_dl_from_giant.pth \
  --output_dir       ./experiments/finetune \
  --epochs           30 \
  --batch_size       8 \
  --lr               1e-4 \
  --num_workers      8 \
  --seed             42

echo "Finished: $(date -Is)"