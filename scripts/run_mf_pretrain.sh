#!/usr/bin/env bash
# MF/BPR pretraining on Last-FM with KGIF hyperparameters.

set -euo pipefail

DATA_DIR=${DATA_DIR:-data/lastfm}
CHECKPOINT=${CHECKPOINT:-checkpoints/mf_lastfm.pt}

python -m src.train_mf \
  --data_dir "${DATA_DIR}" \
  --embed_dim 64 \
  --lr 1e-4 \
  --batch_size 1024 \
  --user_l2_reg 1e-5 \
  --item_l2_reg 1e-5 \
  --early_stop_patience 50 \
  --top_k 20 \
  --seed 2025 \
  --checkpoint "${CHECKPOINT}"
