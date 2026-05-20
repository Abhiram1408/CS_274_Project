"""Batched full-ranking evaluation for top-K implicit recommendation.

Important
---------
* Evaluation uses *full ranking* over all items, not sampled negatives. This
  is what KGIF reports and what makes Recall@20 / NDCG@20 comparable across
  papers.
* Training positives are excluded from the candidate set (their scores are
  pushed to ``-inf`` before top-K).
* Validation / test positives are NOT excluded during their own evaluation —
  they are the ground truth being recovered.
* Evaluation is batched over users to keep GPU memory in check.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch


def _dcg_at_k(rel: np.ndarray, k: int) -> float:
    """Standard DCG with the ``1 / log2(rank + 1)`` discount."""
    rel = rel[:k]
    if rel.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, rel.size + 2))
    return float((rel * discounts).sum())


def evaluate_full_ranking(
    score_fn,
    eval_user_dict: Dict[int, Iterable[int]],
    train_user_dict: Dict[int, Iterable[int]],
    n_items: int,
    top_k: int = 20,
    batch_size: int = 1024,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Evaluate top-K recommendation metrics.

    Parameters
    ----------
    score_fn:
        Callable ``score_fn(user_id_tensor) -> (B, n_items) FloatTensor``.
    eval_user_dict:
        Ground-truth positives for the split being evaluated (valid or test).
    train_user_dict:
        Train positives used to mask the candidate set.
    n_items:
        Number of items (items are id 0..n_items-1).
    top_k:
        Cutoff K.
    batch_size:
        Users per evaluation batch.

    Returns ``{"recall@K", "precision@K", "ndcg@K", "hit@K"}`` averaged over
    users with at least one ground-truth positive.
    """
    if device is None:
        device = torch.device("cpu")

    users: List[int] = [u for u, items in eval_user_dict.items() if len(list(items)) > 0]
    if not users:
        return {
            f"recall@{top_k}": 0.0,
            f"precision@{top_k}": 0.0,
            f"ndcg@{top_k}": 0.0,
            f"hit@{top_k}": 0.0,
        }

    eval_pos = {u: set(eval_user_dict[u]) for u in users}
    train_pos = {u: set(train_user_dict.get(u, [])) for u in users}

    recalls: List[float] = []
    precisions: List[float] = []
    ndcgs: List[float] = []
    hits: List[float] = []

    for start in range(0, len(users), batch_size):
        batch_users = users[start : start + batch_size]
        user_tensor = torch.as_tensor(batch_users, dtype=torch.long, device=device)
        with torch.no_grad():
            scores = score_fn(user_tensor)  # (B, n_items)
        scores = scores.detach()

        # Mask training positives so they cannot be recommended.
        for row, u in enumerate(batch_users):
            tp = train_pos[u]
            if tp:
                idx = torch.as_tensor(list(tp), dtype=torch.long, device=scores.device)
                scores[row].index_fill_(0, idx, float("-inf"))

        topk_vals, topk_idx = torch.topk(scores, k=top_k, dim=-1)
        topk_idx_cpu = topk_idx.cpu().numpy()

        for row, u in enumerate(batch_users):
            gt = eval_pos[u]
            n_gt = len(gt)
            if n_gt == 0:
                continue
            ranked = topk_idx_cpu[row]
            rel = np.asarray([1.0 if int(i) in gt else 0.0 for i in ranked], dtype=np.float32)
            n_hit = float(rel.sum())
            recalls.append(n_hit / n_gt)
            precisions.append(n_hit / top_k)
            hits.append(1.0 if n_hit > 0 else 0.0)
            dcg = _dcg_at_k(rel, top_k)
            ideal = _dcg_at_k(np.ones(min(n_gt, top_k), dtype=np.float32), top_k)
            ndcgs.append(dcg / ideal if ideal > 0 else 0.0)

    return {
        f"recall@{top_k}": float(np.mean(recalls)) if recalls else 0.0,
        f"precision@{top_k}": float(np.mean(precisions)) if precisions else 0.0,
        f"ndcg@{top_k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"hit@{top_k}": float(np.mean(hits)) if hits else 0.0,
    }
