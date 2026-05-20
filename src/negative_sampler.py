"""Negative samplers for recommendation BPR and KG embedding training.

Approximation: KGIF states that negative items are sampled from unobserved
user-item pairs, but does not fully specify whether validation/test positives
are excluded during training negative sampling. We make this configurable via
``exclude_all_positives``.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


class RecNegativeSampler:
    """Uniform negative sampler for (user, item) BPR pairs."""

    def __init__(
        self,
        n_items: int,
        train_user_dict: Dict[int, Iterable[int]],
        all_user_pos_dict: Optional[Dict[int, Iterable[int]]] = None,
        exclude_all_positives: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.n_items = n_items
        self.exclude_all_positives = exclude_all_positives
        # Build set lookups for fast membership tests.
        self._train_pos = {u: set(items) for u, items in train_user_dict.items()}
        if all_user_pos_dict is not None:
            self._all_pos = {u: set(items) for u, items in all_user_pos_dict.items()}
        else:
            self._all_pos = self._train_pos
        self.rng = rng or np.random.default_rng()

    def _forbid(self, user: int) -> set:
        if self.exclude_all_positives:
            return self._all_pos.get(user, set())
        return self._train_pos.get(user, set())

    def sample_one(self, user: int, max_tries: int = 20) -> int:
        forbid = self._forbid(user)
        for _ in range(max_tries):
            j = int(self.rng.integers(0, self.n_items))
            if j not in forbid:
                return j
        # Fallback: scan from a random start.
        start = int(self.rng.integers(0, self.n_items))
        for k in range(self.n_items):
            j = (start + k) % self.n_items
            if j not in forbid:
                return j
        # Pathological: user has interacted with every item.
        return int(self.rng.integers(0, self.n_items))

    def sample_batch(self, users: np.ndarray) -> np.ndarray:
        """Vectorized sample-one-per-user with rejection retries."""
        n = users.shape[0]
        negs = self.rng.integers(0, self.n_items, size=n)
        # Reject and resample collisions.
        for k in range(n):
            u = int(users[k])
            forbid = self._forbid(u)
            if not forbid:
                continue
            j = int(negs[k])
            tries = 0
            while j in forbid and tries < 20:
                j = int(self.rng.integers(0, self.n_items))
                tries += 1
            if j in forbid:
                # Final fallback scan.
                start = int(self.rng.integers(0, self.n_items))
                for o in range(self.n_items):
                    cand = (start + o) % self.n_items
                    if cand not in forbid:
                        j = cand
                        break
            negs[k] = j
        return negs


class KGNegativeSampler:
    """Sample corrupted tails for KG triplets.

    For each positive ``(h, r, t)`` we sample a single negative tail ``t_neg``
    from the full entity set, avoiding known true tails for ``(h, r)`` when
    possible.
    """

    def __init__(
        self,
        n_entities: int,
        true_tails: Dict[Tuple[int, int], Iterable[int]],
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.n_entities = n_entities
        self._true_tails = {k: set(v) for k, v in true_tails.items()}
        self.rng = rng or np.random.default_rng()

    def sample_one(self, h: int, r: int, max_tries: int = 20) -> int:
        forbid = self._true_tails.get((h, r), set())
        for _ in range(max_tries):
            t = int(self.rng.integers(0, self.n_entities))
            if t not in forbid:
                return t
        return int(self.rng.integers(0, self.n_entities))

    def sample_batch(self, heads: np.ndarray, rels: np.ndarray) -> np.ndarray:
        n = heads.shape[0]
        negs = self.rng.integers(0, self.n_entities, size=n)
        for k in range(n):
            forbid = self._true_tails.get((int(heads[k]), int(rels[k])), set())
            if not forbid:
                continue
            t = int(negs[k])
            tries = 0
            while t in forbid and tries < 20:
                t = int(self.rng.integers(0, self.n_entities))
                tries += 1
            negs[k] = t
        return negs
