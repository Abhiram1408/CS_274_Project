# KGIF-Style Reproduction on Last-FM (with Adaptive Fusion Hooks)

A close reproduction of **KGIF** — *Knowledge Graph Attention Network with
Information Fusion for Recommendation* ([arXiv:2501.04161](https://arxiv.org/abs/2501.04161)) —
on the Last-FM knowledge graph recommendation dataset, with clean placeholder
hooks for a future Adaptive Fusion Layer.

---

## 1. Project goal

1. **Baseline (this repo).** Implement a KGIF-style model on Last-FM, using
   the exact hyperparameters reported in the paper where available, and
   clearly mark any unspecified low-level detail as an approximation.
2. **Future extension.** Replace the KGIF multiplicative entity-relation
   fusion with an **Adaptive Fusion Layer** that learns a triplet- or
   user-aware gating between entity-side and relation-side representations.

The placeholder layers are already in place — see
[`src/layers.py`](src/layers.py) (`AdaptiveTripletFusionLayer`,
`AdaptiveUserFusionLayer`).

## 2. Dataset format

Drop the raw Last-FM files into `data/lastfm/`. See
[`data/README.md`](data/README.md) for the exact files and expected sizes.

Preprocessing rewrites only the user-item interaction split into
`train_kgif.txt`, `valid_kgif.txt`, `test_kgif.txt`. The KG files
(`kg_final.txt`, `item_list.txt`, `entity_list.txt`, `relation_list.txt`) are
left untouched.

## 3. Why "KGIF-style reproduction", not "official KGIF"

The official KGIF code release is not currently available. The paper specifies
the high-level architecture, the main hyperparameters, and the Last-FM
statistics, but it does **not** fully specify some low-level implementation
details. Wherever the paper is silent, this codebase picks the simplest
reasonable approximation and marks the spot with:

> Approximation: KGIF paper does not fully specify this implementation detail.

So this is a faithful, paper-driven reproduction, but is not byte-for-byte
identical to the authors' (unreleased) code.

## 4. Details taken directly from KGIF

- Last-FM dataset (23,566 users, 48,123 items, 464,567 KG triplets,
  9 relations, 106,389 total entities, 58,266 non-item entities).
- Train/test/validation split of 70% / 20% / 10%.
- Embedding dimension `64`.
- Optimizer: `Adam`.
- Learning rate `1e-4`.
- Batch size `1024` (recommendation and KG batches).
- Dropout `0.1`.
- Propagation depth `L = 4`.
- Hidden dimensions across layers `[64, 32, 16, 8]`.
- Xavier initialization.
- MF/BPR pretraining for stability.
- Early stopping on validation Recall@20 with patience of 50 consecutive
  epochs.
- Full-ranking Recall@20 / NDCG@20 / Precision@20 / HitRatio@20 evaluation.
- L2 regularization weights `user_l2_reg = 1e-5`, `item_l2_reg = 1e-5`.

## 5. Details that are approximations

These are unavoidable because the paper does not specify them precisely:

- Split random seed (we fix `seed = 2025`).
- Per-user (vs. global) split. We use per-user to preserve every eval user.
- Duplicate user-item interactions: configurable via `--deduplicate`
  (default `true`, matching standard implicit-feedback top-K practice).
- The exact batch schedule for combining the recommendation BPR objective
  with the KG embedding objective. We *alternate* recommendation and KG
  batches step-by-step.
- Exact tensor shapes for attentive propagation. We use a scatter-softmax
  KGAT-style implementation that matches the paper's description.
- Negative sampling: whether validation/test positives are excluded during
  training negative sampling — configurable via
  `--exclude_all_positives_for_neg` (default `true`).
- KG loss weight `lambda_kg`. KGIF combines the two objectives but does not
  report a separate KG weight — we expose `--lambda_kg` (default `1.0`).
- Per-layer L2 normalization on propagation outputs is enabled to stabilize
  multi-layer concatenation, mirroring KGAT but not explicitly stated in
  KGIF.

## 6. Project structure

```
CS_274_Project/
├── README.md
├── requirements.txt
├── configs/
│   └── lastfm.yaml
├── data/
│   ├── README.md
│   └── lastfm/                  # place raw files here
├── scripts/
│   ├── run_preprocess.sh
│   ├── run_mf_pretrain.sh
│   └── run_train_lastfm.sh
└── src/
    ├── __init__.py
    ├── preprocess.py            # 70/20/10 per-user split
    ├── data_loader.py           # loaders + collaborative KG builder
    ├── negative_sampler.py      # rec + KG negative sampling
    ├── layers.py                # TransD, KGIF fusion, attention,
    │                            # bi-interaction, adaptive placeholders
    ├── losses.py                # BPR, KG pairwise logistic, L2
    ├── model.py                 # KGIFModel
    ├── evaluate.py              # batched full-ranking metrics
    ├── train_mf.py              # MF/BPR pretraining
    ├── train.py                 # KGIF training loop
    └── utils.py                 # seeds, IO, device, argparse helpers
```

## 7. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ is required. CUDA is auto-detected; pass `--device cpu` to
force CPU.

## 8. How to run

### 8.1 Preprocess

```bash
bash scripts/run_preprocess.sh
```

This reads `data/lastfm/{train,test,kg_final,item_list,entity_list,relation_list}.txt`
and writes `train_kgif.txt`, `valid_kgif.txt`, `test_kgif.txt`. Dataset
statistics are printed at the end.

### 8.2 MF/BPR pretraining

```bash
bash scripts/run_mf_pretrain.sh
```

Trains a 64-dim MF model with Adam(lr=1e-4) + BPR and saves
`checkpoints/mf_lastfm.pt`. KGIF training will refuse to start with
`--use_mf_pretrain true` until this file exists (or you pass
`--use_mf_pretrain false`).

### 8.3 KGIF-style training

```bash
bash scripts/run_train_lastfm.sh
```

Loads the MF checkpoint, builds the collaborative KG, trains with alternating
recommendation and KG batches, early-stops on validation Recall@20, and then
prints test Recall@20 / NDCG@20 / Precision@20 / HitRatio@20.

All hyperparameters can be overridden on the command line (see
`python -m src.train --help`).

## 9. Extending to Adaptive Fusion (future work)

The model already routes `fusion_type` through to the fusion module:

```python
KGIFModel(..., fusion_type="kgif_multiplicative")   # default, baseline
KGIFModel(..., fusion_type="adaptive_triplet")      # not yet implemented
KGIFModel(..., fusion_type="adaptive_user")         # not yet implemented
```

To plug in the new layer:

1. Implement `AdaptiveTripletFusionLayer` / `AdaptiveUserFusionLayer` in
   `src/layers.py` following the design sketch in their docstrings.
2. In `KGIFModel.__init__`, swap the `self.fusion = KGIFFusion(...)`
   assignment for the new class when `fusion_type` matches.
3. Re-run `scripts/run_train_lastfm.sh` with
   `--fusion_type adaptive_triplet` (or `adaptive_user`).

The KGIF-style baseline must reproduce competitive numbers first; the
adaptive layer is the contribution on top.

## 10. Reference

```
@misc{kgif2025,
  title     = {KGIF: Knowledge Graph Attention Network with Information Fusion for Recommendation},
  year      = {2025},
  eprint    = {2501.04161},
  archivePrefix = {arXiv}
}
```
