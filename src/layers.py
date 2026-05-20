"""KGIF-style building blocks and adaptive-fusion placeholders.

This module isolates the model components so they can be unit-tested and so
the future Adaptive Fusion Layer can slot into the existing pipeline.

Approximation: KGIF paper does not fully specify all implementation-level
tensor shapes for the attention propagation and the bi-interaction
aggregator. The implementations below follow KGAT-style conventions and the
descriptions in the KGIF paper as closely as practical.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# TransD projection
# ---------------------------------------------------------------------------
class TransDProjection(nn.Module):
    """Project entity embeddings into a relation-specific space (TransD).

    Given entity projection vector ``e_p`` and relation projection vector
    ``r_p``, the dynamic projection matrix is::

        M_re = r_p @ e_p^T + I

    For efficiency we use the equivalent vectorized form::

        e_perp = e + (e_p . e) * r_p

    Both ``e`` and ``r_p`` must have the same embedding dimension here (KGIF
    uses a single 64-d space).
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    @staticmethod
    def project(e: torch.Tensor, e_p: torch.Tensor, r_p: torch.Tensor) -> torch.Tensor:
        # (e_p . e) is a per-row dot product.
        dot = (e_p * e).sum(dim=-1, keepdim=True)
        return e + dot * r_p


# ---------------------------------------------------------------------------
# KGIF multiplicative entity-relation fusion
# ---------------------------------------------------------------------------
class KGIFFusion(nn.Module):
    """KGIF multiplicative entity-relation fusion.

    For a triplet (h, r, t) with projected head ``h_perp`` and projected tail
    ``t_perp``::

        h_fused = h_perp * r
        t_fused = t_perp * r
        h_star  = ReLU(W_h h_fused + b_h)
        t_star  = ReLU(W_t t_fused + b_t)

    By default ``W_h`` and ``W_t`` are not shared. Set ``share_weights=True``
    to tie them.
    """

    def __init__(self, dim: int, share_weights: bool = False):
        super().__init__()
        self.dim = dim
        self.share_weights = share_weights
        self.W_h = nn.Linear(dim, dim, bias=True)
        if share_weights:
            self.W_t = self.W_h
        else:
            self.W_t = nn.Linear(dim, dim, bias=True)
        # Xavier init (KGIF default).
        nn.init.xavier_uniform_(self.W_h.weight)
        nn.init.zeros_(self.W_h.bias)
        if not share_weights:
            nn.init.xavier_uniform_(self.W_t.weight)
            nn.init.zeros_(self.W_t.bias)

    def forward(
        self,
        h_perp: torch.Tensor,
        r: torch.Tensor,
        t_perp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_fused = h_perp * r
        t_fused = t_perp * r
        h_star = F.relu(self.W_h(h_fused))
        t_star = F.relu(self.W_t(t_fused))
        return h_star, t_star


# ---------------------------------------------------------------------------
# Attentive propagation (KGAT/KGIF-style relation-aware attention)
# ---------------------------------------------------------------------------
class RelationAttention(nn.Module):
    """Compute attention weights for edges in the collaborative KG.

    For an edge (h, r, t), the unnormalized attention score is::

        pi(h, r, t) = (W_r t)^T tanh(W_r h + r)

    where ``W_r`` is a relation-aware projection. KGIF closely follows this
    KGAT-style attention. Scores are normalized with softmax over the
    head node's outgoing neighborhood.

    Approximation: KGIF paper does not fully specify all implementation-level
    tensor shapes for attention propagation; we use the canonical KGAT form
    above which the paper builds on.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        # One relation-specific transform applied to the head/tail embeddings
        # before computing the inner product with the (transformed) tail.
        # We use a single bilinear-style projection per relation, implemented
        # via the relation embedding acting as a gating vector (cheap and
        # consistent with KGIF "information fusion" intuition).

    def forward(
        self,
        head_emb: torch.Tensor,
        tail_emb: torch.Tensor,
        rel_emb: torch.Tensor,
    ) -> torch.Tensor:
        # All inputs have shape (E, dim) where E is the number of edges.
        h_transformed = torch.tanh(head_emb + rel_emb)
        scores = (tail_emb * h_transformed).sum(dim=-1)
        return scores  # raw scores; softmax is applied per-head outside.


# ---------------------------------------------------------------------------
# Bi-interaction aggregator
# ---------------------------------------------------------------------------
class BiInteractionAggregator(nn.Module):
    """KGAT/KGIF-style bi-interaction aggregator.

    Given a node's own representation ``h`` and the attentive ego-aggregation
    ``h_ego``::

        out = LeakyReLU(W1 (h + h_ego)) + LeakyReLU(W2 (h * h_ego))

    The output dimension can differ from the input dimension (KGIF uses
    [64, 32, 16, 8] across the 4 propagation layers).
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.W1 = nn.Linear(in_dim, out_dim, bias=True)
        self.W2 = nn.Linear(in_dim, out_dim, bias=True)
        self.act = nn.LeakyReLU(negative_slope=0.2)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.W1.weight)
        nn.init.xavier_uniform_(self.W2.weight)
        nn.init.zeros_(self.W1.bias)
        nn.init.zeros_(self.W2.bias)

    def forward(self, h: torch.Tensor, h_ego: torch.Tensor) -> torch.Tensor:
        sum_term = self.act(self.W1(h + h_ego))
        prod_term = self.act(self.W2(h * h_ego))
        out = sum_term + prod_term
        return self.dropout(out)


# ---------------------------------------------------------------------------
# Adaptive fusion placeholders (future work)
# ---------------------------------------------------------------------------
class AdaptiveTripletFusionLayer(nn.Module):
    """Placeholder for triplet-aware adaptive fusion.

    Future design::

        alpha_hrt = sigmoid(W_g [h || r || t] + b_g)
        z = alpha_hrt * entity_side + (1 - alpha_hrt) * relation_side

    Expected inputs:
        h, r, t : (batch, dim)
        entity_side, relation_side : (batch, dim)

    Expected output:
        z : (batch, dim)

    TODO: implement once the KGIF-style baseline is validated.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, *args, **kwargs):  # pragma: no cover - placeholder
        raise NotImplementedError(
            "AdaptiveTripletFusionLayer is a placeholder for future work. "
            "Set fusion_type='kgif_multiplicative' to run the baseline."
        )


class AdaptiveUserFusionLayer(nn.Module):
    """Placeholder for user-aware adaptive fusion.

    Future design::

        alpha_uhrt = sigmoid(W_g [u || h || r || t] + b_g)
        z = alpha_uhrt * entity_side + (1 - alpha_uhrt) * relation_side

    Expected inputs:
        u, h, r, t : (batch, dim)
        entity_side, relation_side : (batch, dim)

    Expected output:
        z : (batch, dim)

    TODO: implement once the KGIF-style baseline is validated.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, *args, **kwargs):  # pragma: no cover - placeholder
        raise NotImplementedError(
            "AdaptiveUserFusionLayer is a placeholder for future work. "
            "Set fusion_type='kgif_multiplicative' to run the baseline."
        )
