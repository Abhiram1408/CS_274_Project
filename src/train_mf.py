"""MF/BPR pretraining for KGIF initialization.

KGIF uses MF-pretrained user/item embeddings to improve stability and
convergence. This script trains a vanilla matrix-factorization model with the
BPR loss using KGIF hyperparameters and saves a checkpoint that
:mod:`src.train` can load.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .data_loader import load_data
from .evaluate import evaluate_full_ranking
from .losses import bpr_loss, l2_regularization
from .negative_sampler import RecNegativeSampler
from .utils import (
    auto_device,
    get_logger,
    save_checkpoint,
    set_seed,
    str2bool,
)

LOGGER = get_logger("train_mf")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class MFBPR(nn.Module):
    def __init__(self, n_users: int, n_items: int, embed_dim: int = 64):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, embed_dim)
        self.item_emb = nn.Embedding(n_items, embed_dim)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

    def score(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        return (self.user_emb(user_ids) * self.item_emb(item_ids)).sum(dim=-1)

    def score_all_items(self, user_ids: torch.Tensor) -> torch.Tensor:
        return self.user_emb(user_ids) @ self.item_emb.weight.t()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MF/BPR pretraining for KGIF.")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--embed_dim", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--early_stop_patience", type=int, default=50)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--user_l2_reg", type=float, default=1e-5)
    p.add_argument("--item_l2_reg", type=float, default=1e-5)
    p.add_argument("--exclude_all_positives_for_neg", type=str2bool, default=True)
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--eval_batch_size", type=int, default=512)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--device", type=str, default="auto",
                   choices=["auto", "cpu", "cuda"])
    p.add_argument("--checkpoint", type=str, default="checkpoints/mf_lastfm.pt")
    return p


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    device = auto_device(args.device)
    LOGGER.info("Device: %s", device)

    data = load_data(args.data_dir)
    if data.train_pairs.shape[0] == 0:
        raise RuntimeError("No training pairs found. Did you run preprocessing?")

    model = MFBPR(data.n_users, data.n_items, args.embed_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    rng = np.random.default_rng(args.seed)
    sampler = RecNegativeSampler(
        n_items=data.n_items,
        train_user_dict=data.train_user_dict,
        all_user_pos_dict=data.all_user_pos_dict,
        exclude_all_positives=args.exclude_all_positives_for_neg,
        rng=rng,
    )

    pairs = torch.as_tensor(data.train_pairs, dtype=torch.long)
    dataset = TensorDataset(pairs)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)

    best_recall = -1.0
    patience = 0
    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for (batch,) in tqdm(loader, desc=f"MF epoch {epoch}", leave=False):
            users = batch[:, 0].to(device)
            pos_items = batch[:, 1].to(device)
            neg_np = sampler.sample_batch(batch[:, 0].numpy())
            neg_items = torch.as_tensor(neg_np, dtype=torch.long, device=device)

            pos_score = model.score(users, pos_items)
            neg_score = model.score(users, neg_items)
            loss = bpr_loss(pos_score, neg_score)
            loss = loss + l2_regularization(
                model.user_emb(users), weight=args.user_l2_reg,
            ) + l2_regularization(
                model.item_emb(pos_items), model.item_emb(neg_items),
                weight=args.item_l2_reg,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        avg_loss = total_loss / max(n_batches, 1)

        if epoch % args.eval_every == 0:
            model.eval()
            with torch.no_grad():
                def score_fn(user_ids: torch.Tensor) -> torch.Tensor:
                    return model.score_all_items(user_ids)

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
                "Epoch %d | loss=%.4f | valid Recall@%d=%.4f NDCG@%d=%.4f",
                epoch, avg_loss, args.top_k, recall, args.top_k,
                metrics[f"ndcg@{args.top_k}"],
            )

            if recall > best_recall:
                best_recall = recall
                patience = 0
                save_checkpoint(
                    {
                        "user_emb": model.user_emb.weight.detach().cpu(),
                        "item_emb": model.item_emb.weight.detach().cpu(),
                        "embed_dim": args.embed_dim,
                        "n_users": data.n_users,
                        "n_items": data.n_items,
                        "epoch": epoch,
                        f"valid_recall@{args.top_k}": recall,
                    },
                    args.checkpoint,
                )
                LOGGER.info("Saved MF checkpoint -> %s", args.checkpoint)
            else:
                patience += 1
                # KGIF: early stopping after 50 consecutive epochs without
                # improvement on validation Recall@20. With eval_every == 1
                # each evaluation round corresponds to one epoch.
                if patience >= args.early_stop_patience:
                    LOGGER.info("Early stopping at epoch %d (patience=%d).", epoch, patience)
                    break

    LOGGER.info("MF/BPR pretraining done. Best valid Recall@%d=%.4f", args.top_k, best_recall)


if __name__ == "__main__":
    main()
