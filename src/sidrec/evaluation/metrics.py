"""Metric formulas; callers own candidate selection, ID mapping and hit semantics.

Tensor functions return one float32 value per example on CPU, matching the native
RPG-family evaluators. The list API retains TIGER's Python-float accumulation.
"""

import math

import torch


def recall_at_k(hits: torch.Tensor, k: int) -> torch.Tensor:
    """Single-target recall; duplicate matches count once and ranks are preserved."""
    return hits[:, :k].any(dim=1).cpu().float()


def ndcg_at_k(hits: torch.Tensor, k: int) -> torch.Tensor:
    """Single-target NDCG, crediting only the first matching candidate."""
    first = hits & (hits.long().cumsum(dim=1) == 1)
    ranks = torch.arange(1, hits.shape[-1] + 1, device=hits.device)
    discount = 1.0 / torch.log2(ranks + 1)
    dcg = torch.where(first, discount, 0)
    return dcg[:, :k].sum(dim=1).cpu().float()


def rank_metrics(
    ranked_items: list[list[int]], targets: list[int], topk: list[int]
) -> dict[str, float]:
    """Invalid IDs (-1) occupy rank slots; repeated items only count once."""
    if not targets or len(ranked_items) != len(targets):
        raise ValueError("Expected one nonempty evaluation batch with matching targets")
    result = {f"{metric}@{k}": 0.0 for metric in ("recall", "ndcg", "fill") for k in topk}
    for ranked, target in zip(ranked_items, targets):
        rank = ranked.index(target) + 1 if target in ranked else math.inf
        for k in topk:
            result[f"recall@{k}"] += float(rank <= k)
            result[f"ndcg@{k}"] += 1 / math.log2(rank + 1) if rank <= k else 0.0
            result[f"fill@{k}"] += len(set(item for item in ranked[:k] if item >= 0)) / k
    return {key: value / len(targets) for key, value in result.items()}


def multi_target_metrics(
    ranked_items: list[list[int]], targets: list[list[int]], topk: list[int]
) -> dict[str, float]:
    """Macro user metrics with binary relevance and standard ideal DCG.

    Empty target sets are excluded (e.g. a user without cold test items).
    Invalid -1 slots retain their ranks; duplicate recommendations count once.
    """
    if len(ranked_items) != len(targets) or not topk or min(topk) < 1:
        raise ValueError("Invalid rankings, targets or cutoffs")
    result = {
        f"{name}@{k}": 0.0
        for name in ("precision", "recall", "ndcg", "mrr", "hit", "fill")
        for k in topk
    }
    users = 0
    for ranked, labels in zip(ranked_items, targets):
        gold = set(labels)
        if not gold:
            continue
        users += 1
        for k in topk:
            seen, ranks = set(), []
            for rank, item in enumerate(ranked[:k], 1):
                if item in gold and item not in seen:
                    ranks.append(rank)
                if item >= 0:
                    seen.add(item)
            result[f"precision@{k}"] += len(ranks) / k
            result[f"recall@{k}"] += len(ranks) / len(gold)
            ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))
            result[f"ndcg@{k}"] += sum(1 / math.log2(rank + 1) for rank in ranks) / ideal
            result[f"mrr@{k}"] += 1 / ranks[0] if ranks else 0.0
            result[f"hit@{k}"] += bool(ranks)
            result[f"fill@{k}"] += len(seen) / k
    if not users:
        raise ValueError("No users with relevant targets")
    return {name: value / users for name, value in result.items()}
