"""Validation-only SETRec mixture selection, independent of report rounding."""

from __future__ import annotations

import math
from collections.abc import Callable
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def select_beta(
    candidates: list[float],
    metric: str,
    validation_metrics: Callable[[float], dict[str, float]],
) -> tuple[float, list[dict[str, float]]]:
    """Maximize unrounded validation values; preserve grid order for exact ties."""
    if not candidates or any(not math.isfinite(beta) or not 0 <= beta <= 1 for beta in candidates):
        raise ValueError("Specify a nonempty beta grid with finite values in [0, 1]")
    results = []
    for beta in candidates:
        metrics = validation_metrics(beta)
        if metric not in metrics or not math.isfinite(metrics[metric]):
            raise ValueError(f"Expected finite validation metric {metric}")
        results.append({**metrics, "beta": beta})
    return max(results, key=lambda row: row[metric])["beta"], results


def evaluate_native_catalog(
    score: Callable[[list[list[int]]], torch.Tensor],
    histories: list[list[int]],
    targets: list[list[int]],
    *,
    topk: list[int],
    batch_size: int,
    groups: dict[str, list[int]] | None = None,
) -> tuple[dict[str, float], dict]:
    """Use native full-vector masked Top-K, including its behavior on tied scores.

    Gathering a restricted catalog first can change Top-K's tie order. Keep the
    author's -1e16 masking and original catalog shape; reuse shared metric formulas.
    """
    import numpy as np
    import torch

    from sidrec.evaluation.metrics import multi_target_metrics

    if not histories or len(histories) != len(targets) or batch_size < 1:
        raise ValueError("Expected matching nonempty evaluation inputs")
    ranked: dict[str, list[list[int]]] = {"all": [], **{name: [] for name in groups or {}}}
    durations = []
    with torch.no_grad():
        for start in range(0, len(histories), batch_size):
            begin = perf_counter()
            scores = score(histories[start : start + batch_size])
            if scores.ndim != 2 or not torch.isfinite(scores).all():
                raise ValueError("Expected finite [batch, catalog] scores")
            for name in ranked:
                ratings = scores
                if name != "all":
                    eligible = torch.zeros(scores.shape[1], dtype=torch.bool, device=scores.device)
                    ids = torch.tensor(groups[name], dtype=torch.long, device=scores.device) - 1
                    eligible[ids] = True
                    ratings = scores.masked_fill(~eligible, -1e16)
                indices = ratings.topk(min(max(topk), scores.shape[1]), dim=-1).indices
                ranked[name].extend((indices + 1).cpu().tolist())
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
