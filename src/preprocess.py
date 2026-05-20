"""Preprocessing for the Last-FM KG recommendation dataset (KGIF-style).

Reads the raw Last-FM files (``train.txt``, ``test.txt``, ``kg_final.txt``,
``item_list.txt``, ``entity_list.txt``, ``relation_list.txt``) and produces a
KGIF-style 70/20/10 train/test/validation split written to:

    train_kgif.txt
    valid_kgif.txt
    test_kgif.txt

Each output file uses the same ``user_id item_id item_id ...`` line format as
the inputs. The KG files are not modified.

Approximation: KGIF reports a 70/20/10 split but does not specify the random
seed or whether the split is global or per-user. We use per-user splitting to
preserve evaluation users.
"""

from __future__ import annotations

import argparse
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from .utils import get_logger, set_seed, str2bool

LOGGER = get_logger("preprocess")


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def _read_user_item_file(path: str) -> Dict[int, List[int]]:
    """Parse a ``user_id item_id item_id ...`` file into ``{user: [items]}``."""
    data: Dict[int, List[int]] = {}
    if not os.path.isfile(path):
        LOGGER.warning("Interaction file not found: %s (skipping)", path)
        return data
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            user = int(parts[0])
            items = [int(x) for x in parts[1:]]
            data.setdefault(user, []).extend(items)
    return data


def _count_lines(path: str) -> int:
    if not os.path.isfile(path):
        return 0
    with open(path, "r") as f:
        return sum(1 for _ in f)


def _count_kg(path: str) -> Tuple[int, int]:
    """Return (#triplets, #relations) seen in kg_final.txt."""
    if not os.path.isfile(path):
        return 0, 0
    rels = set()
    n = 0
    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            rels.add(int(parts[1]))
            n += 1
    return n, len(rels)


def _count_entities(path: str) -> int:
    """Count remap entities in entity_list.txt (skipping header if present)."""
    if not os.path.isfile(path):
        return 0
    n = 0
    with open(path, "r") as f:
        for i, line in enumerate(f):
            parts = line.strip().split()
            if not parts:
                continue
            # Skip a likely header row like "org_id remap_id".
            try:
                int(parts[0])
            except ValueError:
                if i == 0:
                    continue
                continue
            n += 1
    return n


def _count_items(path: str) -> int:
    if not os.path.isfile(path):
        return 0
    n = 0
    with open(path, "r") as f:
        for i, line in enumerate(f):
            parts = line.strip().split()
            if not parts:
                continue
            try:
                int(parts[0])
            except ValueError:
                if i == 0:
                    continue
                continue
            n += 1
    return n


def _write_user_item_file(path: str, data: Dict[int, List[int]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for user in sorted(data.keys()):
            items = data[user]
            if not items:
                # Do not emit empty rows — KGIF-style loaders treat them as users
                # with no positives, which breaks evaluation.
                continue
            f.write(f"{user} " + " ".join(str(i) for i in items) + "\n")


# ---------------------------------------------------------------------------
# Split logic
# ---------------------------------------------------------------------------
def per_user_split(
    user_items: Dict[int, List[int]],
    train_ratio: float,
    valid_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]], Dict[int, List[int]]]:
    """Per-user random 70/20/10 split.

    For each user we shuffle their positive items and slice the list so that:

    * at least 1 item is in train (if the user has any items at all),
    * remaining items are partitioned into validation and test proportionally,
    * users with too few items still keep all of them in train (no eval).
    """
    assert abs(train_ratio + valid_ratio + test_ratio - 1.0) < 1e-6, (
        "Ratios must sum to 1.0"
    )
    rng = random.Random(seed)
    train, valid, test = {}, {}, {}
    for user, items in user_items.items():
        if not items:
            continue
        items = list(items)
        rng.shuffle(items)
        n = len(items)
        if n == 1:
            train[user] = items
            continue
        n_train = max(1, int(round(n * train_ratio)))
        n_train = min(n_train, n - 1)  # leave at least one for eval
        remaining = n - n_train
        # Split remaining into valid/test using their relative weights.
        rel_test = test_ratio / (valid_ratio + test_ratio)
        n_test = int(round(remaining * rel_test))
        n_test = min(max(n_test, 0), remaining)
        n_valid = remaining - n_test
        train_items = items[:n_train]
        valid_items = items[n_train : n_train + n_valid]
        test_items = items[n_train + n_valid :]
        if train_items:
            train[user] = train_items
        if valid_items:
            valid[user] = valid_items
        if test_items:
            test[user] = test_items
    return train, valid, test


def merge_user_items(
    *sources: Dict[int, List[int]],
    deduplicate: bool,
) -> Dict[int, List[int]]:
    """Merge user->items dicts; optionally deduplicate to implicit binary feedback."""
    merged: Dict[int, List[int]] = defaultdict(list)
    for src in sources:
        for u, items in src.items():
            merged[u].extend(items)
    if deduplicate:
        # Approximation: KGIF reports raw interaction count close to the
        # repeated-event count. For top-K implicit recommendation, deduplicated
        # binary user-item pairs are cleaner. We expose --deduplicate to run
        # either variant.
        return {u: sorted(set(items)) for u, items in merged.items()}
    return {u: list(items) for u, items in merged.items()}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="KGIF-style Last-FM preprocessing.")
    p.add_argument("--data_dir", type=str, required=True,
                   help="Directory containing the raw Last-FM files.")
    p.add_argument("--train_ratio", type=float, default=0.70)
    p.add_argument("--valid_ratio", type=float, default=0.10)
    p.add_argument("--test_ratio", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--deduplicate", type=str2bool, default=True,
                   help="Deduplicate (user, item) pairs to binary implicit feedback.")
    return p


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)

    data_dir = args.data_dir
    train_path = os.path.join(data_dir, "train.txt")
    test_path = os.path.join(data_dir, "test.txt")
    kg_path = os.path.join(data_dir, "kg_final.txt")
    item_list_path = os.path.join(data_dir, "item_list.txt")
    entity_list_path = os.path.join(data_dir, "entity_list.txt")
    relation_list_path = os.path.join(data_dir, "relation_list.txt")

    LOGGER.info("Loading raw interactions from %s", data_dir)
    raw_train = _read_user_item_file(train_path)
    raw_test = _read_user_item_file(test_path)

    raw_train_inter = sum(len(v) for v in raw_train.values())
    raw_test_inter = sum(len(v) for v in raw_test.values())
    LOGGER.info("Raw train interactions: %d", raw_train_inter)
    LOGGER.info("Raw test  interactions: %d", raw_test_inter)

    merged = merge_user_items(raw_train, raw_test, deduplicate=args.deduplicate)
    n_users = len(merged)
    all_items = set()
    for items in merged.values():
        all_items.update(items)
    n_items_seen = len(all_items)

    LOGGER.info("Building per-user 70/20/10 split (seed=%d)", args.seed)
    # Approximation: KGIF reports a 70/20/10 split but does not specify the
    # random seed or whether the split is global or per-user. We use per-user
    # splitting to preserve evaluation users.
    train_split, valid_split, test_split = per_user_split(
        merged,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    # Guarantee that every user being evaluated has at least 1 training item.
    moved = 0
    for u in list(valid_split.keys()) + list(test_split.keys()):
        if u not in train_split or not train_split[u]:
            # Borrow one item from the side that has more samples.
            src = valid_split if u in valid_split and valid_split[u] else test_split
            if src.get(u):
                train_split.setdefault(u, []).append(src[u].pop(0))
                moved += 1
    if moved:
        LOGGER.info("Re-assigned %d items to train so eval users have positives.", moved)

    # Write outputs.
    _write_user_item_file(os.path.join(data_dir, "train_kgif.txt"), train_split)
    _write_user_item_file(os.path.join(data_dir, "valid_kgif.txt"), valid_split)
    _write_user_item_file(os.path.join(data_dir, "test_kgif.txt"), test_split)

    n_train_int = sum(len(v) for v in train_split.values())
    n_valid_int = sum(len(v) for v in valid_split.values())
    n_test_int = sum(len(v) for v in test_split.values())

    n_kg, n_rel = _count_kg(kg_path)
    n_entity = _count_entities(entity_list_path)
    n_items_listed = _count_items(item_list_path)
    n_items = max(n_items_seen, n_items_listed)

    LOGGER.info("==================== Dataset statistics ====================")
    LOGGER.info("Users:                          %d", n_users)
    LOGGER.info("Items (from item_list.txt):     %d", n_items_listed)
    LOGGER.info("Items (seen in interactions):   %d", n_items_seen)
    LOGGER.info("Raw train interactions:         %d", raw_train_inter)
    LOGGER.info("Raw test  interactions:         %d", raw_test_inter)
    LOGGER.info("Final train interactions:       %d", n_train_int)
    LOGGER.info("Final valid interactions:       %d", n_valid_int)
    LOGGER.info("Final test  interactions:       %d", n_test_int)
    LOGGER.info("KG triplets:                    %d", n_kg)
    LOGGER.info("Relations:                      %d", n_rel)
    LOGGER.info("Total entities (entity_list):   %d", n_entity)
    LOGGER.info("Non-item entities:              %d", max(0, n_entity - n_items_listed))
    LOGGER.info("============================================================")


if __name__ == "__main__":
    main()
