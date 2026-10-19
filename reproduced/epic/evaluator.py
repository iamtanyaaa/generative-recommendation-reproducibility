"""Unique-SID item-level evaluation, independent of the concrete model."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch
from torch import Tensor

from reproduced.epic.decoding import RecommendationBatch
from sidrec.evaluation.metrics import ndcg_at_k, recall_at_k


@torch.no_grad()
def evaluate(
    batches: Iterable[dict[str, Tensor]],
    recommend: Callable[[dict[str, Tensor]], RecommendationBatch],
    topk: list[int],
    device: torch.device,
) -> dict[str, float]:
    """Average per-user metrics; invalid, ambiguous and repeated slots keep rank."""
    if not topk or min(topk) < 1:
        raise ValueError("topk must be nonempty and positive")
    totals: dict[str, float] = {}
    latencies = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    examples, slots = 0, 0
    for batch in batches:
        batch = {key: value.to(device) for key, value in batch.items()}
        result = recommend(batch)
        predictions, labels = result.item_ids, batch["labels"].reshape(-1)
        if predictions.shape != (len(labels), max(topk)):
            raise ValueError("Recommendation shape must equal [batch, max(topk)]")
        hits = predictions.eq(labels[:, None]) & predictions.gt(0)
        for k in topk:
            for name, values in (
                (f"recall@{k}", recall_at_k(hits, k)),
                (f"ndcg@{k}", ndcg_at_k(hits, k)),
            ):
                totals[name] = totals.get(name, 0.0) + float(values.sum())
            unique = [len(set(row[:k]) - {-1}) for row in predictions.tolist()]
            totals[f"fill@{k}"] = totals.get(f"fill@{k}", 0.0) + sum(unique) / k
        for name in (
            "num_invalid_sids",
            "num_ambiguous_sids",
            "num_duplicate_items",
            "num_model_calls",
            "num_conditional_states",
            "num_candidates_considered",
        ):
            totals[name] = totals.get(name, 0.0) + result.trace.get(name, 0)
        for name, seconds in result.trace.get("timings", {}).items():
            totals[f"seconds/{name}"] = totals.get(f"seconds/{name}", 0.0) + seconds
        if "timings" in result.trace:
            latencies.append(result.trace["timings"]["total"])
        examples += len(labels)
        slots += predictions.numel()
    if not examples:
        raise ValueError("Cannot evaluate an empty split")
    for name in list(totals):
        if "@" in name:
            totals[name] /= examples
    totals["invalid_sid_rate"] = totals["num_invalid_sids"] / slots
    totals["ambiguous_sid_rate"] = totals["num_ambiguous_sids"] / slots
    totals["duplicate_rate"] = totals["num_duplicate_items"] / slots
    totals["examples"] = examples
    if latencies:
        values = torch.tensor(latencies, dtype=torch.float64) * 1000
        totals["batch_latency_p50_ms"] = float(values.quantile(0.5))
        totals["batch_latency_p95_ms"] = float(values.quantile(0.95))
        totals["throughput_examples_per_second"] = examples / sum(latencies)
    if device.type == "cuda":
        totals["peak_allocated_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    return totals
