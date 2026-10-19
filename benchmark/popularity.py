"""Offline popularity diagnostics; no fitting or recommendation changes.

build_popularity_groups receives ALL users' full train+validation histories,
not just the evaluation cohort or model-truncated histories. Each user contributes
at most one count to an item. analyze_popularity receives matched evaluation rows:
{'uid': hashable, 'targets': iterable[item_id], 'rankings': {model: list[item_id]}}.
Optional 'history' is ignored deliberately: group construction is independent.
Targets are unique warm items; invalid/duplicate recommendation slots remain in
place. Model rankings may be shorter than k. All supplied rows must be eligible
warm users with at least one warm target. Item IDs must be hashable and sortable.
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any


def build_popularity_groups(
    histories: Mapping[Any, Iterable[Any]], catalog: Iterable[Any] | None = None
) -> dict:
    """Partition reach ties into three nonempty groups closest to cumulative thirds.

    Minimize sum of absolute cumulative-mass deviations at the two boundaries.
    Exact ties prefer the earlier first boundary, then earlier second boundary.
    Raises when fewer than three distinct reach values exist; never splits ties.
    """
    reach = Counter()
    for history in histories.values():
        reach.update(set(history))
    items = set(reach) if catalog is None else set(catalog)
    if not items or any(reach[item] == 0 for item in items):
        raise ValueError("Require a nonempty warm catalog with positive pretest reach")
    blocks = {}
    for item in sorted(items):
        blocks.setdefault(reach[item], []).append(item)
    blocks = sorted(blocks.items())
    if len(blocks) < 3:
        raise ValueError("Three nonempty tie-preserving groups require three reach values")
    cumulative = [0]
    for count, ids in blocks:
        cumulative.append(cumulative[-1] + count * len(ids))
    total = cumulative[-1]
    # Integer distances avoid floating-point decisions at ties. O(number of ties).
    best_first = None
    best = None
    for second in range(2, len(blocks)):
        first = second - 1
        candidate = (abs(3 * cumulative[first] - total), first)
        best_first = min(best_first, candidate) if best_first else candidate
        score = (best_first[0] + abs(3 * cumulative[second] - 2 * total), best_first[1], second)
        best = min(best, score) if best else score
    _, first, second = best
    groups = {}
    for name, lo, hi in zip(
        ("low", "medium", "high"), (0, first, second), (first, second, len(blocks))
    ):
        ids = sorted(item for _, block in blocks[lo:hi] for item in block)
        mass = sum(reach[item] for item in ids)
        groups[name] = {
            "item_ids": ids,
            "catalog_items": len(ids),
            "reach_min": blocks[lo][0],
            "reach_max": blocks[hi - 1][0],
            "pretest_user_item_mass": mass,
            "pretest_mass_share": mass / total,
        }
    return {
        "definition": "unique_pretest_users_per_item",
        "partition": "closest_cumulative_mass_thirds_without_splitting_reach_ties",
        "pretest_users": len(histories),
        "catalog_items": len(items),
        "pretest_user_item_mass": total,
        "groups": groups,
    }


def analyze_popularity(rows: Iterable[dict], grouping: dict, k: int = 10) -> dict:
    """Return conditional macro Recall, exposure, additive Recall and coverage.

    conditional_recall averages only users having targets in the group; null for
    no support. recall_contribution averages hits / ALL warm targets over ALL
    users and sums to overall macro Recall. exposure uses k slots per user,
    including invalid/missing/duplicate slots in its denominator. Coverage is the
    fraction of group catalog items appearing at least once in valid top-k.
    """
    rows = list(rows)
    if k < 1 or not rows:
        raise ValueError("Need k >= 1 and a nonempty matched warm cohort")
    groups = {name: set(info["item_ids"]) for name, info in grouping["groups"].items()}
    catalog = set().union(*groups.values())
    if sum(map(len, groups.values())) != len(catalog):
        raise ValueError("Groups must be disjoint")
    if any(not group for group in groups.values()):
        raise ValueError("Groups must be nonempty")
    models = set(rows[0]["rankings"])
    if not models:
        raise ValueError("Need at least one model")
    seen_uids = set()
    prepared = []
    for row in rows:
        if row["uid"] in seen_uids:
            raise ValueError("Duplicate user")
        seen_uids.add(row["uid"])
        if set(row["rankings"]) != models:
            raise ValueError("Every model must have the identical evaluation cohort")
        targets = set(row["targets"]) & catalog
        if not targets:
            raise ValueError("Every row must have at least one warm target")
        prepared.append((row, targets))
    n = len(rows)
    support = {}
    for name, group in groups.items():
        support[name] = {
            "users": sum(bool(targets & group) for _, targets in prepared),
            "unique_user_item_targets": sum(len(targets & group) for _, targets in prepared),
            "macro_target_share": sum(
                len(targets & group) / len(targets) for _, targets in prepared
            )
            / n,
            "catalog_items": len(group),
        }
    output = {"users": n, "k": k, "support": support, "models": {}}
    for model in sorted(models):
        sums = {name: Counter() for name in groups}
        covered = {name: set() for name in groups}
        recall_sum = fill_sum = 0.0
        for row, targets in prepared:
            # A set removes repeated item IDs but never promotes ranks after k.
            valid = set(row["rankings"][model][:k]) & catalog
            hits = valid & targets
            recall_sum += len(hits) / len(targets)
            fill_sum += len(valid) / k
            for name, group in groups.items():
                gt = targets & group
                gh = hits & group
                sums[name]["recall_contribution"] += len(gh) / len(targets)
                sums[name]["exposure"] += len(valid & group) / k
                if gt:
                    sums[name]["conditional_recall"] += len(gh) / len(gt)
                covered[name].update(valid & group)
        result = {"recall": recall_sum / n, "fill": fill_sum / n, "groups": {}}
        for name, group in groups.items():
            users = support[name]["users"]
            result["groups"][name] = {
                "conditional_recall": sums[name]["conditional_recall"] / users if users else None,
                "recall_contribution": sums[name]["recall_contribution"] / n,
                "exposure": sums[name]["exposure"] / n,
                "catalog_coverage": len(covered[name]) / len(group),
                "covered_catalog_items": len(covered[name]),
            }
        output["models"][model] = result
    return output
