#!/usr/bin/env bash
# KGIF-style preprocessing for Last-FM.
# Produces train_kgif.txt / valid_kgif.txt / test_kgif.txt in $DATA_DIR.

set -euo pipefail

DATA_DIR=${DATA_DIR:-data/lastfm}

python -m src.preprocess \
  --data_dir "${DATA_DIR}" \
  --train_ratio 0.70 \
  --valid_ratio 0.10 \
  --test_ratio 0.20 \
  --seed 2025 \
  --deduplicate true
