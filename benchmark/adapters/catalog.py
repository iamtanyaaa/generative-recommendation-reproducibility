"""Small item-ID boundaries shared by catalog scorers and SID generators."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import torch


def rank_scores(scores: torch.Tensor, item_ids: Sequence[int], k: int) -> list[list[int]]:
    """Rank an explicit eligible catalog; ties use ascending canonical item ID."""
    if scores.ndim != 2 or scores.shape[1] != len(item_ids) or k < 1:
        raise ValueError("Scores must have one column per catalog item")
    if len(set(item_ids)) != len(item_ids) or any(item < 1 for item in item_ids):
        raise ValueError("Catalog must contain unique positive item IDs")
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite catalog scores")
    order = sorted(range(len(item_ids)), key=item_ids.__getitem__)
    ordered = scores[:, order]
    ranks = ordered.argsort(dim=1, descending=True, stable=True)[:, :k].cpu().tolist()
    return [[item_ids[order[index]] for index in row] for row in ranks]


def resolve_sids(
    proposals: Sequence[Sequence[Sequence[int]]],
    item_ids: Sequence[int],
    catalog_sids: Sequence[Sequence[int]],
) -> list[list[int]]:
    """Resolve only singleton catalog preimages; preserve invalid/duplicate slots.

    Pass the same eligible catalog used by full-catalog scorers. Collision suffixes
    remain part of each method's full SID. Ambiguous tuples receive no item credit.
    Resolution never uses the ground-truth target or refills a beam.
    """
    if len(item_ids) != len(catalog_sids) or len(set(item_ids)) != len(item_ids):
        raise ValueError("SID rows must align bijectively with catalog item IDs")
    if any(item < 1 for item in item_ids):
        raise ValueError("Padding is not a catalog item")
    reverse: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for item, codes in zip(item_ids, catalog_sids):
        reverse[tuple(codes)].append(item)
    return [
        [items[0] if len(items := reverse.get(tuple(codes), [])) == 1 else -1 for codes in row]
        for row in proposals
    ]


def audit_sids(codes: torch.Tensor, items: int, positions: int, size: int | Sequence[int]) -> dict:
    """Validate local code geometry and expose identity loss before model training."""
    if codes.shape != (items, positions) or codes.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            "SID table must have one integer row per train item and expected positions"
        )
    sizes = [size] * positions if isinstance(size, int) else list(size)
    if len(sizes) != positions or any(value < 1 for value in sizes):
        raise ValueError("SID vocabulary sizes must be positive, one per position")
    limits = codes.new_tensor(sizes)
    if not items or bool(((codes < 0) | (codes >= limits)).any()):
        raise ValueError("Local SID codes must lie within each position's vocabulary")
    _, counts = torch.unique(codes.cpu(), dim=0, return_counts=True)
    singleton = int(counts.eq(1).sum())
    return {
        "items": items,
        "positions": positions,
        "vocabulary_sizes": sizes,
        "unique_tuples": len(counts),
        "singleton_items": singleton,
        "ambiguous_items": items - singleton,
        "largest_collision": int(counts.max()),
        "occupied_codes_per_position": [len(torch.unique(column)) for column in codes.T],
    }
