"""MaskGR SID metrics and native evaluation aggregation."""

from __future__ import annotations

import torch

from .data import move_batch
from .model import DiscreteDiffusionModule
from .retrieval import recommend


def sid_metrics(
    generated: torch.Tensor,
    scores: torch.Tensor,
    targets: torch.Tensor,
    topk: list[int],
    *,
    semantics: str = "release",
) -> dict[str, torch.Tensor]:
    """Paper metrics credit the first hit; release mode normalizes duplicate matches."""
    relevant = (generated == targets[:, None, :]).all(-1).int()
    if semantics not in ("release", "single_target"):
        raise ValueError("Unknown SID metric semantics")
    result = {}
    for k in topk:
        selected = relevant.gather(1, scores.topk(k).indices)
        if semantics == "single_target":
            selected = selected * selected.cumsum(1).eq(1)
            discount = torch.log2(torch.arange(2, k + 2, device=scores.device))
            result[f"ndcg@{k}"] = (selected / discount).sum(1)
            result[f"recall@{k}"] = selected.sum(1).float()
            continue
        ideal = relevant.topk(k).values
        discount = torch.log2(torch.arange(2, k + 2, device=scores.device))
        ideal_dcg = (ideal / discount).sum(1)
        result[f"ndcg@{k}"] = (selected / discount).sum(1) / torch.where(
            ideal_dcg == 0,
            torch.ones_like(ideal_dcg),
            ideal_dcg,
        )
        result[f"recall@{k}"] = selected.sum(1) / relevant.sum(1).clamp(min=1, max=k)
    return result


@torch.no_grad()
def evaluate(
    model: DiscreteDiffusionModule,
    loader,
    topk: list[int],
    semantics: str = "release",
    *,
    distributed: bool = False,
) -> dict[str, float]:
    """Aggregate per-example native metrics; no retraining or dataset access here."""
    model.eval()
    totals: dict[str, float] = {f"{metric}@{k}": 0.0 for metric in ("recall", "ndcg") for k in topk}
    count = 0
    for batch in loader:
        generated, scores, targets = recommend(model, move_batch(batch, model.device))
        for key, values in sid_metrics(
            generated, scores, targets, topk, semantics=semantics
        ).items():
            totals[key] = totals.get(key, 0.0) + values.sum().item()
        count += generated.shape[0]
    if distributed:
        values = torch.tensor([count, *totals.values()], dtype=torch.float64, device=model.device)
        torch.distributed.all_reduce(values)
        count = int(values[0].item())
        totals = dict(zip(totals, values[1:].tolist()))
    if count == 0:
        raise ValueError("Cannot evaluate an empty dataset")
    return {key: value / count for key, value in totals.items()}
