"""KGIF-style model for the Last-FM dataset.

Reference: KGIF — Knowledge Graph Attention Network with Information Fusion for
Recommendation (arXiv:2501.04161).

Pipeline
--------
1. Embeddings for users, entities (items + non-item attributes), relations,
   and TransD projection vectors (entity + relation).
2. KG embedding loss via TransD with a pairwise logistic objective.
3. KGIF information-fusion: ``h_perp * r`` and ``t_perp * r`` followed by
   non-shared linear+ReLU transforms produce ``h_star`` and ``t_star``.
4. Attentive propagation over the collaborative knowledge graph (user-item
   edges + KG edges + inverse edges). Each layer:
       - computes relation-aware attention coefficients,
       - aggregates neighbor information,
       - applies the bi-interaction aggregator with dropout.
5. Concatenate per-layer representations to form final user / item embeddings.
6. Recommendation score = dot product of final embeddings.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    BiInteractionAggregator,
    KGIFFusion,
    RelationAttention,
    TransDProjection,
)


# Approximation: KGIF defines a combined objective but does not fully specify
# the practical batch schedule for KG and recommendation updates. We use
# alternating recommendation and KG batches in train.py.


class KGIFModel(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_entities: int,
        n_relations: int,            # number of base KG relations
        embed_dim: int = 64,
        layer_dims: Optional[List[int]] = None,
        dropout: float = 0.1,
        fusion_type: str = "kgif_multiplicative",
        share_fusion_weights: bool = False,
        n_interact_relations: int = 1,  # user-item interaction relation
    ) -> None:
        super().__init__()
        if layer_dims is None:
            layer_dims = [64, 32, 16, 8]

        self.n_users = n_users
        self.n_entities = n_entities
        self.n_relations = n_relations
        self.embed_dim = embed_dim
        self.layer_dims = list(layer_dims)
        self.dropout = dropout
        self.fusion_type = fusion_type
        self.share_fusion_weights = share_fusion_weights
        self.n_interact_relations = n_interact_relations

        # Total number of relations including the user-item interaction relation
        # and its inverse counterparts. We mirror data_loader.build_collaborative_kg.
        # Layout:
        #   [0 .. n_relations - 1]                          : KG relations
        #   [n_relations]                                   : user->item relation
        #   [n_relations + 1 .. 2*n_relations + 1]          : inverse relations
        self.n_total_relations = 2 * (self.n_relations + self.n_interact_relations)

        # Embeddings.
        self.user_embedding = nn.Embedding(n_users, embed_dim)
        self.entity_embedding = nn.Embedding(n_entities, embed_dim)
        self.relation_embedding = nn.Embedding(self.n_total_relations, embed_dim)

        # TransD projection vectors.
        self.entity_proj = nn.Embedding(n_entities, embed_dim)
        self.relation_proj = nn.Embedding(self.n_total_relations, embed_dim)

        # KGIF fusion module (used for KG loss training).
        if fusion_type == "kgif_multiplicative":
            self.fusion = KGIFFusion(embed_dim, share_weights=share_fusion_weights)
        elif fusion_type in {"adaptive_triplet", "adaptive_user"}:
            raise NotImplementedError(
                f"Fusion type '{fusion_type}' is not yet implemented. "
                f"Use 'kgif_multiplicative' for the KGIF-style baseline."
            )
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

        # Attentive propagation modules.
        self.attention = RelationAttention(embed_dim)
        self.aggregators = nn.ModuleList()
        in_d = embed_dim
        for out_d in self.layer_dims:
            self.aggregators.append(BiInteractionAggregator(in_d, out_d, dropout=dropout))
            in_d = out_d

        # Initialization.
        self._init_parameters()

    # ------------------------------------------------------------------
    # Initialization & MF pretrain loading
    # ------------------------------------------------------------------
    def _init_parameters(self) -> None:
        for emb in (
            self.user_embedding,
            self.entity_embedding,
            self.relation_embedding,
            self.entity_proj,
            self.relation_proj,
        ):
            nn.init.xavier_uniform_(emb.weight)

    def load_mf_pretrain(
        self,
        user_embeddings: torch.Tensor,
        item_embeddings: torch.Tensor,
        n_items: int,
    ) -> None:
        """Initialize user/item embeddings from MF/BPR pretraining.

        Non-item entity rows keep their Xavier initialization. Item rows are
        replaced with the MF item embeddings.
        """
        if user_embeddings.shape != self.user_embedding.weight.shape:
            raise ValueError(
                f"User embedding shape mismatch: MF={tuple(user_embeddings.shape)}, "
                f"model={tuple(self.user_embedding.weight.shape)}"
            )
        if item_embeddings.shape[1] != self.entity_embedding.weight.shape[1]:
            raise ValueError("Embedding dim mismatch between MF and KGIF model.")
        if item_embeddings.shape[0] != n_items:
            raise ValueError(
                f"Item count mismatch: MF has {item_embeddings.shape[0]} rows, "
                f"loader reports {n_items} items."
            )
        with torch.no_grad():
            self.user_embedding.weight.copy_(user_embeddings)
            # KGIF assumes item ids == entity ids for the item slice.
            self.entity_embedding.weight[:n_items].copy_(item_embeddings)

    # ------------------------------------------------------------------
    # KG-side scoring
    # ------------------------------------------------------------------
    def _project_entity(self, e_ids: torch.Tensor, r_ids: torch.Tensor) -> torch.Tensor:
        e = self.entity_embedding(e_ids)
        e_p = self.entity_proj(e_ids)
        r_p = self.relation_proj(r_ids)
        return TransDProjection.project(e, e_p, r_p)

    def kg_score(self, h_ids: torch.Tensor, r_ids: torch.Tensor, t_ids: torch.Tensor) -> torch.Tensor:
        """TransD scoring: ``- || h_perp + r - t_perp ||_2^2``."""
        h_perp = self._project_entity(h_ids, r_ids)
        t_perp = self._project_entity(t_ids, r_ids)
        r = self.relation_embedding(r_ids)
        diff = h_perp + r - t_perp
        return -(diff ** 2).sum(dim=-1)

    def kg_loss_components(
        self,
        h_ids: torch.Tensor,
        r_ids: torch.Tensor,
        t_pos: torch.Tensor,
        t_neg: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(pos_score, neg_score)`` for the KG pairwise loss.

        The KGIF information-fusion transforms h, t through ``h_star``,
        ``t_star``; we apply them and re-compute the score in the fused space::

            score = - || h_star + r - t_star ||_2^2

        This keeps the fusion in the gradient path so that ``W_h``, ``W_t``
        and the relation embedding all receive a learning signal.
        """
        r = self.relation_embedding(r_ids)
        h_perp = self._project_entity(h_ids, r_ids)
        t_perp_pos = self._project_entity(t_pos, r_ids)
        t_perp_neg = self._project_entity(t_neg, r_ids)

        h_star_pos, t_star_pos = self.fusion(h_perp, r, t_perp_pos)
        # Reuse the same h_star for the negative tail (h is the same anchor).
        h_star_neg, t_star_neg = self.fusion(h_perp, r, t_perp_neg)

        pos_score = -((h_star_pos + r - t_star_pos) ** 2).sum(dim=-1)
        neg_score = -((h_star_neg + r - t_star_neg) ** 2).sum(dim=-1)
        return pos_score, neg_score

    # ------------------------------------------------------------------
    # Attentive propagation over the collaborative KG
    # ------------------------------------------------------------------
    def _compute_attention(self, ckg: torch.Tensor) -> torch.Tensor:
        """Compute per-edge attention coefficients (softmax over each head).

        ``ckg`` is a ``(E, 3)`` long tensor of ``[h, r, t]`` ids where ``h``
        and ``t`` are indices into the unified ``(users || entities)``
        embedding table; ``r`` indexes ``relation_embedding``.

        Returns a ``(E,)`` float tensor of normalized attention weights.

        Approximation: KGIF paper does not fully specify all
        implementation-level tensor shapes for attention propagation. We use a
        scatter-based softmax over each head's outgoing neighborhood, matching
        the KGAT-style formulation that KGIF builds on.
        """
        n_total_nodes = self.n_users + self.n_entities
        head_ids = ckg[:, 0]
        rel_ids = ckg[:, 1]
        tail_ids = ckg[:, 2]

        head_emb = self._lookup_node(head_ids)
        tail_emb = self._lookup_node(tail_ids)
        rel_emb = self.relation_embedding(rel_ids)

        raw = self.attention(head_emb, tail_emb, rel_emb)  # (E,)

        # Numerically stable scatter-softmax over edges sharing a head.
        # Step 1: per-head max for stability.
        head_max = torch.full(
            (n_total_nodes,), float("-inf"), device=raw.device, dtype=raw.dtype
        )
        head_max = head_max.scatter_reduce(0, head_ids, raw, reduce="amax", include_self=True)
        raw_stable = raw - head_max[head_ids]
        exp_raw = torch.exp(raw_stable)

        # Step 2: per-head normalizing sum.
        denom = torch.zeros(n_total_nodes, device=raw.device, dtype=raw.dtype)
        denom = denom.scatter_add(0, head_ids, exp_raw)
        # Avoid divide-by-zero for isolated nodes (their edges contribute 0).
        denom = denom.clamp(min=1e-12)
        return exp_raw / denom[head_ids]

    def _lookup_node(self, node_ids: torch.Tensor) -> torch.Tensor:
        """Look up a node embedding from the unified user||entity table.

        Node ids less than ``n_entities`` index ``entity_embedding``; node ids
        ``>= n_entities`` index ``user_embedding`` after the offset.
        """
        is_user = node_ids >= self.n_entities
        out = torch.empty(
            node_ids.shape[0], self.embed_dim,
            device=node_ids.device, dtype=self.entity_embedding.weight.dtype,
        )
        if is_user.any():
            u_idx = node_ids[is_user] - self.n_entities
            out[is_user] = self.user_embedding(u_idx)
        if (~is_user).any():
            e_idx = node_ids[~is_user]
            out[~is_user] = self.entity_embedding(e_idx)
        return out

    def _ego_aggregate(
        self,
        node_embeddings: torch.Tensor,
        ckg: torch.Tensor,
        attn: torch.Tensor,
    ) -> torch.Tensor:
        """Weighted sum of tail embeddings into each head node."""
        n_total_nodes = node_embeddings.shape[0]
        head_ids = ckg[:, 0]
        tail_ids = ckg[:, 2]
        tail_emb = node_embeddings[tail_ids]
        weighted = tail_emb * attn.unsqueeze(-1)
        out = torch.zeros_like(node_embeddings)
        out.scatter_add_(0, head_ids.unsqueeze(-1).expand_as(weighted), weighted)
        return out

    def propagate(self, ckg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run multi-layer attentive propagation and return final user & entity reps.

        The returned tensors concatenate every layer's output (including the
        layer-0 input) so they have dim = ``embed_dim + sum(layer_dims)``.
        """
        # Build the unified node table: [entities ; users].
        node_embeddings = torch.cat(
            [self.entity_embedding.weight, self.user_embedding.weight], dim=0
        )

        attn = self._compute_attention(ckg)  # (E,)

        layer_outputs = [node_embeddings]
        for agg in self.aggregators:
            ego = self._ego_aggregate(node_embeddings, ckg, attn)
            node_embeddings = agg(node_embeddings, ego)
            # L2-normalize each layer's output to stabilize multi-layer concat
            # (standard KGAT trick). Approximation: KGIF does not specify this
            # but it improves training stability when concatenating layers of
            # different dimensions.
            node_embeddings = F.normalize(node_embeddings, p=2, dim=-1)
            layer_outputs.append(node_embeddings)

        final = torch.cat(layer_outputs, dim=-1)
        entity_final = final[: self.n_entities]
        user_final = final[self.n_entities :]
        return user_final, entity_final

    # ------------------------------------------------------------------
    # Recommendation scoring
    # ------------------------------------------------------------------
    def score_users_items(
        self,
        user_final: torch.Tensor,
        entity_final: torch.Tensor,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
    ) -> torch.Tensor:
        u = user_final[user_ids]
        i = entity_final[item_ids]
        return (u * i).sum(dim=-1)

    def score_all_items(
        self,
        user_final: torch.Tensor,
        entity_final: torch.Tensor,
        user_ids: torch.Tensor,
        n_items: int,
    ) -> torch.Tensor:
        """Score every item for a batch of users (used for full-ranking eval)."""
        u = user_final[user_ids]                 # (B, D)
        item_mat = entity_final[:n_items]        # (n_items, D)
        return u @ item_mat.t()                  # (B, n_items)
