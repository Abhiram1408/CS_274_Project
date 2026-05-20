"""Loss functions used by the KGIF-style model."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def bpr_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    """Standard BPR loss::

        L = - mean(log sigmoid(s_pos - s_neg))

    ``softplus(-x)`` is the numerically stable form of ``-log sigmoid(x)``.
    """
    diff = pos_scores - neg_scores
    return F.softplus(-diff).mean()


def kg_pairwise_logistic(
    pos_score: torch.Tensor,
    neg_score: torch.Tensor,
) -> torch.Tensor:
    """Pairwise logistic loss for KG triplets.

    Higher score = better triplet, so we maximize ``score(pos) - score(neg)``::

        L_KG = - mean(log sigmoid(s_pos - s_neg))
    """
    return F.softplus(-(pos_score - neg_score)).mean()


def l2_regularization(*tensors: torch.Tensor, weight: float = 0.0) -> torch.Tensor:
    """Sum of squared L2 norms scaled by ``weight``."""
    if weight == 0.0 or len(tensors) == 0:
        return torch.tensor(0.0, device=tensors[0].device if tensors else "cpu")
    reg = sum((t ** 2).sum() for t in tensors)
    return weight * 0.5 * reg / tensors[0].size(0)
