#!/usr/bin/env bash
# KGIF-style training on Last-FM with paper-reported hyperparameters.

set -euo pipefail

DATA_DIR=${DATA_DIR:-data/lastfm}
MF_CHECKPOINT=${MF_CHECKPOINT:-checkpoints/mf_lastfm.pt}
CHECKPOINT=${CHECKPOINT:-checkpoints/kgif_lastfm.pt}

python -m src.train \
  --data_dir "${DATA_DIR}" \
  --embed_dim 64 \
  --layers 64,32,16,8 \
  --lr 1e-4 \
  --batch_size 1024 \
  --kg_batch_size 1024 \
  --dropout 0.1 \
  --user_l2_reg 1e-5 \
  --item_l2_reg 1e-5 \
  --lambda_kg 1.0 \
  --fusion_type kgif_multiplicative \
  --share_fusion_weights false \
  --use_mf_pretrain true \
  --mf_checkpoint "${MF_CHECKPOINT}" \
  --early_stop_patience 50 \
  --top_k 20 \
  --seed 2025 \
  --checkpoint "${CHECKPOINT}"
