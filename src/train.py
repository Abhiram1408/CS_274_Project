"""KGIF-style training loop for the Last-FM dataset.

The script:
  1. seeds RNGs,
  2. loads data and builds the collaborative knowledge graph,
  3. initializes the KGIF model (optionally from an MF/BPR checkpoint),
  4. alternates a recommendation BPR batch with a KG pairwise-logistic batch
     each step (Approximation: KGIF defines a combined objective but does not
     fully specify the practical batch schedule for KG and recommendation
     updates),
  5. evaluates on the validation split each epoch (KGIF early-stops on
     validation Recall@20 with patience = 50 consecutive epochs),
  6. loads the best checkpoint and reports test metrics.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .data_loader import build_collaborative_kg, load_data
from .evaluate import evaluate_full_ranking
from .losses import bpr_loss, kg_pairwise_logistic, l2_regularization
from .model import KGIFModel
from .negative_sampler import KGNegativeSampler, RecNegativeSampler
from .utils import (
    auto_device,
    get_logger,
    load_checkpoint,
    parse_int_list,
    save_checkpoint,
    set_seed,
    str2bool,
)

LOGGER = get_logger("train")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="KGIF-style training.")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--dataset", type=str, default="lastfm")
    p.add_argument("--embed_dim", type=int, default=64)
    p.add_argument("--layers", type=parse_int_list, default="64,32,16,8")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--kg_batch_size", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--early_stop_patience", type=int, default=50)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--user_l2_reg", type=float, default=1e-5)
    p.add_argument("--item_l2_reg", type=float, default=1e-5)
    p.add_argument("--lambda_kg", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--fusion_type", type=str, default="kgif_multiplicative",
                   choices=["kgif_multiplicative", "adaptive_triplet", "adaptive_user"])
    p.add_argument("--share_fusion_weights", type=str2bool, default=False)
    p.add_argument("--use_mf_pretrain", type=str2bool, default=True)
    p.add_argument("--mf_checkpoint", type=str, default="checkpoints/mf_lastfm.pt")
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--deduplicate", type=str2bool, default=True,
                   help="Only used for documentation/logging; preprocessing has already applied it.")
    p.add_argument("--exclude_all_positives_for_neg", type=str2bool, default=True)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--checkpoint", type=str, default="checkpoints/kgif_lastfm.pt")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return p


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _maybe_load_mf(model: KGIFModel, ckpt_path: str, n_items: int) -> None:
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"--use_mf_pretrain is true but MF checkpoint {ckpt_path!r} was not "
            f"found. Either run scripts/run_mf_pretrain.sh first or pass "
            f"--use_mf_pretrain false."
        )
    state = load_checkpoint(ckpt_path, map_location="cpu")
    if state.get("embed_dim") != model.embed_dim:
        raise ValueError(
            f"MF checkpoint embed_dim={state.get('embed_dim')} does not match "
            f"model embed_dim={model.embed_dim}."
        )
    model.load_mf_pretrain(state["user_emb"], state["item_emb"], n_items=n_items)
    LOGGER.info("Loaded MF pretraining from %s (epoch %s, valid_recall=%s).",
                ckpt_path, state.get("epoch"),
                {k: v for k, v in state.items() if "recall" in k.lower()})


def _build_score_fn(model: KGIFModel, ckg_tensor: torch.Tensor, n_items: int):
    """Return a closure suitable for evaluate_full_ranking."""
    def score_fn(user_ids: torch.Tensor) -> torch.Tensor:
        user_final, entity_final = model.propagate(ckg_tensor)
        return model.score_all_items(user_final, entity_final, user_ids, n_items)
    return score_fn


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    device = auto_device(args.device)
    LOGGER.info("Device: %s | seed=%d | deduplicate=%s", device, args.seed, args.deduplicate)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    data = load_data(args.data_dir)
    if data.train_pairs.shape[0] == 0:
        raise RuntimeError("No training pairs found. Did you run preprocessing?")

    ckg = build_collaborative_kg(data, add_inverse=True)
    LOGGER.info("Collaborative KG edges (with inverses): %d", ckg.shape[0])
    ckg_tensor = torch.as_tensor(ckg, dtype=torch.long, device=device)

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = KGIFModel(
        n_users=data.n_users,
        n_entities=data.n_entities,
        n_relations=data.n_relations,
        embed_dim=args.embed_dim,
        layer_dims=args.layers,
        dropout=args.dropout,
        fusion_type=args.fusion_type,
        share_fusion_weights=args.share_fusion_weights,
        n_interact_relations=1,
    ).to(device)

    if args.use_mf_pretrain:
        _maybe_load_mf(model, args.mf_checkpoint, n_items=data.n_items)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # ------------------------------------------------------------------
    # Samplers and batches
    # ------------------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    rec_sampler = RecNegativeSampler(
        n_items=data.n_items,
        train_user_dict=data.train_user_dict,
        all_user_pos_dict=data.all_user_pos_dict,
        exclude_all_positives=args.exclude_all_positives_for_neg,
        rng=rng,
    )
    kg_sampler = KGNegativeSampler(
        n_entities=data.n_entities,
        true_tails=data.true_tails,
        rng=rng,
    ) if data.kg_triplets.size else None

    rec_pairs = torch.as_tensor(data.train_pairs, dtype=torch.long)
    rec_dataset = TensorDataset(rec_pairs)
    rec_loader = DataLoader(
        rec_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False,
    )

    if kg_sampler is not None:
        kg_triplets_tensor = torch.as_tensor(data.kg_triplets, dtype=torch.long)
        kg_dataset = TensorDataset(kg_triplets_tensor)
        kg_loader = DataLoader(
            kg_dataset, batch_size=args.kg_batch_size, shuffle=True, drop_last=False,
        )
    else:
        kg_loader = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    best_recall = -1.0
    patience = 0
    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        # Alternate recommendation and KG batches step-by-step.
        rec_iter = iter(rec_loader)
        kg_iter = iter(kg_loader) if kg_loader is not None else None
        n_rec_batches = len(rec_loader)
        running_rec = 0.0
        running_kg = 0.0
        running_total = 0.0

        pbar = tqdm(range(n_rec_batches), desc=f"Epoch {epoch}", leave=False)
        for _ in pbar:
            # --- Recommendation batch (BPR) ---
            (rec_batch,) = next(rec_iter)
            users = rec_batch[:, 0].to(device)
            pos_items = rec_batch[:, 1].to(device)
            neg_np = rec_sampler.sample_batch(rec_batch[:, 0].numpy())
            neg_items = torch.as_tensor(neg_np, dtype=torch.long, device=device)

            user_final, entity_final = model.propagate(ckg_tensor)
            pos_score = model.score_users_items(user_final, entity_final, users, pos_items)
            neg_score = model.score_users_items(user_final, entity_final, users, neg_items)
            l_rec = bpr_loss(pos_score, neg_score)

            l_reg = l2_regularization(
                model.user_embedding(users), weight=args.user_l2_reg,
            ) + l2_regularization(
                model.entity_embedding(pos_items), model.entity_embedding(neg_items),
                weight=args.item_l2_reg,
            )

            # --- KG batch (TransD + pairwise logistic via fusion) ---
            l_kg = torch.tensor(0.0, device=device)
            if kg_iter is not None:
                try:
                    (kg_batch,) = next(kg_iter)
                except StopIteration:
                    kg_iter = iter(kg_loader)
                    (kg_batch,) = next(kg_iter)
                h_ids = kg_batch[:, 0].to(device)
                r_ids = kg_batch[:, 1].to(device)
                t_pos = kg_batch[:, 2].to(device)
                t_neg_np = kg_sampler.sample_batch(kg_batch[:, 0].numpy(), kg_batch[:, 1].numpy())
                t_neg = torch.as_tensor(t_neg_np, dtype=torch.long, device=device)
                pos_kg, neg_kg = model.kg_loss_components(h_ids, r_ids, t_pos, t_neg)
                l_kg = kg_pairwise_logistic(pos_kg, neg_kg)

            loss = l_rec + args.lambda_kg * l_kg + l_reg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_rec += float(l_rec.item())
            running_kg += float(l_kg.item()) if isinstance(l_kg, torch.Tensor) else 0.0
            running_total += float(loss.item())
            pbar.set_postfix(rec=f"{l_rec.item():.4f}", kg=f"{float(l_kg):.4f}")

        avg_rec = running_rec / max(n_rec_batches, 1)
        avg_kg = running_kg / max(n_rec_batches, 1)
        avg_total = running_total / max(n_rec_batches, 1)

        # ------------------------------------------------------------------
        # Validation
        # ------------------------------------------------------------------
        if epoch % args.eval_every == 0:
            model.eval()
            with torch.no_grad():
                score_fn = _build_score_fn(model, ckg_tensor, data.n_items)
                metrics = evaluate_full_ranking(
                    score_fn=score_fn,
                    eval_user_dict=data.valid_user_dict,
                    train_user_dict=data.train_user_dict,
                    n_items=data.n_items,
                    top_k=args.top_k,
                    batch_size=args.eval_batch_size,
                    device=device,
                )
            recall = metrics[f"recall@{args.top_k}"]
            LOGGER.info(
                "Epoch %d | rec=%.4f kg=%.4f total=%.4f | valid R@%d=%.4f N@%d=%.4f P@%d=%.4f H@%d=%.4f",
                epoch, avg_rec, avg_kg, avg_total, args.top_k, recall,
                args.top_k, metrics[f"ndcg@{args.top_k}"],
                args.top_k, metrics[f"precision@{args.top_k}"],
                args.top_k, metrics[f"hit@{args.top_k}"],
            )

            if recall > best_recall:
                best_recall = recall
                patience = 0
                save_checkpoint(
                    {
                        "model_state": model.state_dict(),
                        "args": vars(args),
                        "epoch": epoch,
                        f"valid_recall@{args.top_k}": recall,
                    },
                    args.checkpoint,
                )
                LOGGER.info("Saved KGIF checkpoint -> %s", args.checkpoint)
            else:
                patience += 1
                # KGIF: early stopping on validation Recall@20 with patience
                # measured in 50 consecutive epochs. With eval_every == 1
                # patience counts epochs directly; otherwise it counts
                # evaluation rounds.
                if patience >= args.early_stop_patience:
                    LOGGER.info(
                        "Early stopping at epoch %d (no improvement for %d evaluations).",
                        epoch, patience,
                    )
                    break

    # ------------------------------------------------------------------
    # Test evaluation on best checkpoint
    # ------------------------------------------------------------------
    if os.path.isfile(args.checkpoint):
        state = load_checkpoint(args.checkpoint, map_location=str(device))
        model.load_state_dict(state["model_state"])
        LOGGER.info("Loaded best checkpoint from epoch %s.", state.get("epoch"))
    model.eval()
    with torch.no_grad():
        score_fn = _build_score_fn(model, ckg_tensor, data.n_items)
        test_metrics = evaluate_full_ranking(
            score_fn=score_fn,
            eval_user_dict=data.test_user_dict,
            train_user_dict=data.train_user_dict,
            n_items=data.n_items,
            top_k=args.top_k,
            batch_size=args.eval_batch_size,
            device=device,
        )

    LOGGER.info("=================== Test metrics (full-ranking) ===================")
    for k, v in test_metrics.items():
        LOGGER.info("  %-12s : %.4f", k, v)
    LOGGER.info("===================================================================")


if __name__ == "__main__":
    main()
