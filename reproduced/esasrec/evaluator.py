"""Full catalog ranking and source-native validation loss/sampling."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from sidrec.evaluation.metrics import rank_metrics

from .data import histories
from .model import sampled_softmax


def ranked_batch(model, rows: list[dict], ids: torch.Tensor, settings: dict, split: str) -> list:
    scores = model.catalog_scores(ids)
    if split == "validation":
        # Author callback filters nonzero truncated x; PAD remains eligible.
        for index, row in enumerate(ids):
            scores[index, row[row.ne(0)]] = -torch.inf
    else:
        scores[:, 0] = -torch.inf
        for index, row in enumerate(rows):
            scores[index, row["history"]] = -torch.inf
    return scores.topk(min(max(settings["topk"]), scores.shape[1]), dim=1).indices.tolist()


@torch.no_grad()
def evaluate(model: torch.nn.Module, rows: list[dict], settings: dict, *, split: str) -> dict:
    model.eval()
    device = next(model.parameters()).device
    totals = {f"{name}@{k}": 0.0 for k in settings["topk"] for name in ("recall", "ndcg")}
    if not rows:
        raise ValueError("No evaluation targets")
    for start in range(0, len(rows), settings["batch_size"]):
        batch = rows[start : start + settings["batch_size"]]
        ids = histories([row["history"] for row in batch], settings["max_history"]).to(device)
        ranked = ranked_batch(model, batch, ids, settings, split)
        metrics = rank_metrics(ranked, [row["target"] for row in batch], settings["topk"])
        for name in totals:
            totals[name] += metrics[name] * len(batch)
    return {name: value / len(rows) for name, value in totals.items()}


@torch.no_grad()
def validate(model: torch.nn.Module, loader: DataLoader, settings: dict) -> tuple[dict, float]:
    """Run the actual sampled validation loss, then full catalog RecallCallback.

    Iterating this nonshuffled DataLoader and its per-user negative sampler is
    essential: both advance CPU RNG before the next training epoch.
    """
    model.eval()
    device = next(model.parameters()).device
    totals: dict[str, float] = {}
    users, loss_total = 0, 0.0
    for batch in loader:
        batch = {name: value.to(device) for name, value in batch.items()}
        candidates = torch.cat([batch["y"].unsqueeze(-1), batch["negatives"]], dim=-1)
        logits = model(batch["x"], candidates)[:, -1:, :]
        loss = sampled_softmax(logits, batch["y"])
        rows = [{"target": int(value)} for value in batch["y"].flatten()]
        ranked = ranked_batch(model, rows, batch["x"], settings, "validation")
        metrics = rank_metrics(ranked, [row["target"] for row in rows], settings["topk"])
        for name, value in metrics.items():
            if not name.startswith("fill"):
                totals[name] = totals.get(name, 0.0) + value * len(rows)
        loss_total += float(loss) * len(rows)
        users += len(rows)
    if not users:
        raise ValueError("No validation targets")
    return {name: value / users for name, value in totals.items()}, loss_total / users
