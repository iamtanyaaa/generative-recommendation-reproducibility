"""Common item-level scoring, independent of a model's native reproduction metrics."""

from __future__ import annotations

from typing import Callable, Iterable

from sidrec.evaluation.metrics import multi_target_metrics

from .data import Query


def evaluate(
    queries: Iterable[Query],
    predictions: Iterable[tuple[int, list[int]]],
    catalog: set[int],
    topk: tuple[int, ...] = (5, 10, 20),
    *,
    on_user: Callable[[Query, list[int], list[int]], None] | None = None,
) -> dict:
    """Stream macro-user metrics; invalid/duplicate slots retain their rank.

    Score both all targets and warm targets against the same train-only catalog.
    Primary selection is warm NDCG@10. Seen items remain eligible, including on
    repeat-listen datasets. The adapter must return unique item IDs or -1 slots;
    this evaluator never refills, reranks or resolves ambiguous SIDs.
    """
    from itertools import zip_longest

    if (
        not catalog
        or any(item < 1 for item in catalog)
        or not topk
        or min(topk) < 1
        or len(set(topk)) != len(topk)
    ):
        raise ValueError("Expected a positive train catalog and positive cutoffs")
    totals: dict[str, dict[str, float]] = {"all": {}, "warm": {}}
    counts = {"all": 0, "warm": 0}
    users = cold_users = targets = cold_targets = invalid = duplicates = slots = 0
    for query, prediction in zip_longest(queries, predictions):
        if query is None or prediction is None or prediction[0] != query.uid:
            raise ValueError("Predictions must match evaluation users and their order exactly")
        if not query.targets:
            raise ValueError("Evaluation query has no targets")
        ranked = prediction[1][: max(topk)]
        seen = set()
        checked = []
        for item in ranked:
            if not isinstance(item, int) or isinstance(item, bool):
                raise ValueError("Recommendations must contain integer item IDs")
            valid = item in catalog
            duplicate = valid and item in seen
            invalid += not valid
            duplicates += duplicate
            slots += 1
            checked.append(item if valid and not duplicate else -1)
            if valid:
                seen.add(item)
        users += 1
        cold_users += not query.history
        unique_targets = list(dict.fromkeys(query.targets))
        warm = [item for item in unique_targets if item in catalog]
        targets += len(unique_targets)
        cold_targets += len(unique_targets) - len(warm)
        for scope, gold in (("all", unique_targets), ("warm", warm)):
            if not gold or (scope == "warm" and not query.history):
                continue
            values = multi_target_metrics([checked], [gold], list(topk))
            counts[scope] += 1
            for key, value in values.items():
                totals[scope][key] = totals[scope].get(key, 0.0) + value
        if on_user is not None:
            on_user(query, ranked, checked)
    if not users:
        raise ValueError("No evaluation users")
    return {
        "metrics": {
            scope: {key: value / counts[scope] for key, value in sums.items()}
            for scope, sums in totals.items()
        },
        "counts": {
            "users": users,
            "scored_users": counts,
            "cold_users": cold_users,
            "targets": targets,
            "cold_targets": cold_targets,
            "invalid_slots": invalid,
            "duplicate_slots": duplicates,
            "returned_slots": slots,
        },
    }
