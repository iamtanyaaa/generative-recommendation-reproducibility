"""Full-catalog ranking for native profiles with multiple held-out items."""

from collections.abc import Callable
from time import perf_counter

import numpy as np
import torch

from .metrics import multi_target_metrics


@torch.no_grad()
def evaluate_catalog(
    score: Callable[[list[list[int]]], torch.Tensor],
    histories: list[list[int]],
    targets: list[list[int]],
    *,
    topk: list[int],
    batch_size: int,
    groups: dict[str, list[int]] | None = None,
) -> tuple[dict[str, float], dict]:
    """Rows/columns use 1-based item IDs; source profiles do not filter history.

    Optional warm/cold groups restrict both the candidate catalog and targets.
    Times include synchronized scoring and Top-K, and exclude catalog preparation.
    """
    if not histories or len(histories) != len(targets) or batch_size < 1:
        raise ValueError("Expected matching nonempty evaluation inputs")
    ranked: dict[str, list[list[int]]] = {"all": [], **{name: [] for name in groups or {}}}
    durations = []
    for start in range(0, len(histories), batch_size):
        begin = perf_counter()
        scores = score(histories[start : start + batch_size])
        if scores.ndim != 2 or not torch.isfinite(scores).all():
            raise ValueError("Expected finite [batch, catalog] scores")
        for name in ranked:
            if name == "all":
                candidates = torch.arange(scores.shape[1], device=scores.device)
            else:
                candidates = torch.tensor(groups[name], dtype=torch.long, device=scores.device) - 1
            indices = scores[:, candidates].topk(min(max(topk), len(candidates)), dim=-1).indices
            ranked[name].extend((candidates[indices] + 1).cpu().tolist())
        durations.append(perf_counter() - begin)
    metrics = multi_target_metrics(ranked["all"], targets, topk)
    for name, catalog in (groups or {}).items():
        eligible = set(catalog)
        labels = [[item for item in row if item in eligible] for row in targets]
        count = sum(bool(row) for row in labels)
        metrics[f"{name}/users"] = count
        if count:
            metrics.update(
                {
                    f"{name}/{key}": value
                    for key, value in multi_target_metrics(ranked[name], labels, topk).items()
                }
            )
    return metrics, {
        "users": len(histories),
        "batch_size": batch_size,
        "latency_unit": "batch",
        "scope": "history encoding + catalog scoring + topk + CPU transfer; no warmup",
        "p50_seconds": float(np.percentile(durations, 50)),
        "p95_seconds": float(np.percentile(durations, 95)),
        "throughput_users_per_second": len(histories) / sum(durations),
        "num_model_calls": len(durations),
    }
