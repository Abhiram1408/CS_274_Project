"""Data loaders for KGIF-style Last-FM training.

The loader assumes:

* ``train_kgif.txt`` / ``valid_kgif.txt`` / ``test_kgif.txt`` contain the
  user-item splits produced by :mod:`src.preprocess`.
* ``kg_final.txt`` contains the KG triplets ``head relation tail``.
* ``item_list.txt`` lists ``original_item_id remap_item_id freebase_id`` rows.
  We treat the remap_item_id as the entity id of an item (KGIF aligns item ids
  with the entity space).
* ``entity_list.txt`` lists ``original_entity_id remap_entity_id`` rows; the
  total number of entities determines the entity embedding table.
* ``relation_list.txt`` lists relation URIs and their remap ids.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .utils import get_logger

LOGGER = get_logger("data_loader")


# ---------------------------------------------------------------------------
# Mappings
# ---------------------------------------------------------------------------
def _read_two_col(path: str) -> Dict[int, int]:
    """Parse files like ``original_id remap_id [extra...]``."""
    out: Dict[int, int] = {}
    if not os.path.isfile(path):
        return out
    with open(path, "r") as f:
        for i, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                orig = int(parts[0])
                remap = int(parts[1])
            except ValueError:
                # Likely a header row — skip.
                continue
            out[orig] = remap
    return out


def _read_relation_list(path: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    if not os.path.isfile(path):
        return out
    with open(path, "r") as f:
        for i, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                remap = int(parts[1])
            except ValueError:
                continue
            out[parts[0]] = remap
    return out


# ---------------------------------------------------------------------------
# User-item splits
# ---------------------------------------------------------------------------
def _read_user_item_file(path: str) -> Dict[int, List[int]]:
    data: Dict[int, List[int]] = {}
    if not os.path.isfile(path):
        LOGGER.warning("Missing interaction file: %s", path)
        return data
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            user = int(parts[0])
            items = [int(x) for x in parts[1:]]
            if not items:
                continue
            data[user] = items
    return data


# ---------------------------------------------------------------------------
# Main container
# ---------------------------------------------------------------------------
@dataclass
class KGIFData:
    # User-item splits.
    train_user_dict: Dict[int, List[int]] = field(default_factory=dict)
    valid_user_dict: Dict[int, List[int]] = field(default_factory=dict)
    test_user_dict: Dict[int, List[int]] = field(default_factory=dict)
    all_user_pos_dict: Dict[int, set] = field(default_factory=dict)

    # Sizes.
    n_users: int = 0
    n_items: int = 0
    n_entities: int = 0     # includes items + non-item entities
    n_relations: int = 0    # base relations (not counting inverses)

    # KG.
    kg_triplets: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.int64))
    true_tails: Dict[Tuple[int, int], set] = field(default_factory=dict)

    # Training (user, pos) pairs cached as numpy.
    train_pairs: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int64))


def load_data(
    data_dir: str,
    train_filename: str = "train_kgif.txt",
    valid_filename: str = "valid_kgif.txt",
    test_filename: str = "test_kgif.txt",
    kg_filename: str = "kg_final.txt",
    item_list_filename: str = "item_list.txt",
    entity_list_filename: str = "entity_list.txt",
    relation_list_filename: str = "relation_list.txt",
) -> KGIFData:
    """Load all data needed for KGIF-style training."""

    train_path = os.path.join(data_dir, train_filename)
    valid_path = os.path.join(data_dir, valid_filename)
    test_path = os.path.join(data_dir, test_filename)
    kg_path = os.path.join(data_dir, kg_filename)
    item_list_path = os.path.join(data_dir, item_list_filename)
    entity_list_path = os.path.join(data_dir, entity_list_filename)
    relation_list_path = os.path.join(data_dir, relation_list_filename)

    if not os.path.isfile(train_path):
        raise FileNotFoundError(
            f"Could not find {train_path}. Did you run scripts/run_preprocess.sh?"
        )

    LOGGER.info("Loading user-item splits from %s", data_dir)
    train_ud = _read_user_item_file(train_path)
    valid_ud = _read_user_item_file(valid_path)
    test_ud = _read_user_item_file(test_path)

    # Aggregate known positives across all splits for negative-sampling exclusion.
    all_pos: Dict[int, set] = defaultdict(set)
    for ud in (train_ud, valid_ud, test_ud):
        for u, items in ud.items():
            all_pos[u].update(items)

    # Mappings.
    items_map = _read_two_col(item_list_path)            # orig -> remap (=entity id)
    entities_map = _read_two_col(entity_list_path)       # orig -> remap (entity id space)
    relations_map = _read_relation_list(relation_list_path)

    # Sizes.
    n_users = max(
        max(train_ud.keys(), default=-1),
        max(valid_ud.keys(), default=-1),
        max(test_ud.keys(), default=-1),
    ) + 1

    # Item ids equal entity ids for items (KGIF assumption); we still validate.
    if items_map:
        item_ids = list(items_map.values())
        n_items = max(item_ids) + 1
    else:
        # Fall back to the largest item id we observed in interactions.
        seen_items = set()
        for ud in (train_ud, valid_ud, test_ud):
            for items in ud.values():
                seen_items.update(items)
        n_items = (max(seen_items) + 1) if seen_items else 0

    if entities_map:
        n_entities = max(entities_map.values()) + 1
    else:
        n_entities = n_items

    # KG.
    triplets: List[Tuple[int, int, int]] = []
    true_tails: Dict[Tuple[int, int], set] = defaultdict(set)
    relations_seen: set = set()
    if os.path.isfile(kg_path):
        with open(kg_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                h, r, t = int(parts[0]), int(parts[1]), int(parts[2])
                triplets.append((h, r, t))
                true_tails[(h, r)].add(t)
                relations_seen.add(r)
        kg_array = np.asarray(triplets, dtype=np.int64)
    else:
        LOGGER.warning("KG file not found at %s — KG losses will be skipped.", kg_path)
        kg_array = np.zeros((0, 3), dtype=np.int64)

    n_relations = max(len(relations_map), len(relations_seen))
    if relations_map:
        n_relations = max(n_relations, max(relations_map.values()) + 1)

    # Bound entity table to be at least as large as ids actually used in KG.
    if kg_array.size:
        n_entities = max(n_entities, int(kg_array[:, [0, 2]].max()) + 1)

    # Cache train pairs as a numpy array for fast batching.
    pairs: List[Tuple[int, int]] = []
    for u, items in train_ud.items():
        for i in items:
            pairs.append((u, i))
    train_pairs = np.asarray(pairs, dtype=np.int64) if pairs else np.zeros((0, 2), dtype=np.int64)

    LOGGER.info("Users: %d | Items: %d | Entities: %d | Relations: %d",
                n_users, n_items, n_entities, n_relations)
    LOGGER.info("Train pairs: %d | Valid users: %d | Test users: %d | KG triplets: %d",
                len(train_pairs), len(valid_ud), len(test_ud), len(kg_array))

    return KGIFData(
        train_user_dict=train_ud,
        valid_user_dict=valid_ud,
        test_user_dict=test_ud,
        all_user_pos_dict=dict(all_pos),
        n_users=n_users,
        n_items=n_items,
        n_entities=n_entities,
        n_relations=n_relations,
        kg_triplets=kg_array,
        true_tails=dict(true_tails),
        train_pairs=train_pairs,
    )


# ---------------------------------------------------------------------------
# Collaborative knowledge graph (user-item edges + KG edges)
# ---------------------------------------------------------------------------
def build_collaborative_kg(
    data: KGIFData,
    interact_relation_id: Optional[int] = None,
    add_inverse: bool = True,
) -> np.ndarray:
    """Build the collaborative knowledge graph as a triplet array ``[h, r, t]``.

    User-item interactions are added as a new relation (id = ``n_relations`` by
    default) so they can participate in attentive propagation. User ids are
    offset by ``n_entities`` so they live in their own slice of the embedding
    table that the model maintains.

    Approximation: KGIF paper does not fully specify all implementation-level
    tensor shapes for attention propagation. We follow the KGAT convention of
    encoding user-item interactions as an extra relation with inverse edges.
    """
    if interact_relation_id is None:
        interact_relation_id = data.n_relations  # next free id

    extra: List[Tuple[int, int, int]] = []
    user_offset = data.n_entities
    for u, items in data.train_user_dict.items():
        for i in items:
            extra.append((user_offset + u, interact_relation_id, i))

    if data.kg_triplets.size:
        base = data.kg_triplets
    else:
        base = np.zeros((0, 3), dtype=np.int64)

    if extra:
        extra_arr = np.asarray(extra, dtype=np.int64)
        ckg = np.concatenate([base, extra_arr], axis=0)
    else:
        ckg = base

    if add_inverse and ckg.size:
        # Reverse edges with a parallel relation id ``r + n_total_relations``.
        n_total_relations = max(interact_relation_id + 1, data.n_relations + 1)
        inv = ckg.copy()
        inv[:, [0, 2]] = inv[:, [2, 0]]
        inv[:, 1] = inv[:, 1] + n_total_relations
        ckg = np.concatenate([ckg, inv], axis=0)

    return ckg
