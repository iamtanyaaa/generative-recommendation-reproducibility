"""Single-target item metrics for fixed-length TIGER beam outputs."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from sidrec.evaluation.metrics import rank_metrics

from .data import collate


@torch.no_grad()
def evaluate_preference(
    model,
    examples,
    sids: torch.Tensor,
    settings: dict,
    device: torch.device,
    use_amp: bool,
    use_bf16: bool,
) -> dict[str, float]:
    """Source invalid-ID removal and equal weighting of batch means, plus user diagnostics."""
    from .decoding import preference_beam_search

    catalog = {
        tuple(code): index
        for index, code in enumerate((sids + torch.tensor([1, 257, 513, 769])).tolist())
    }
    model.eval()
    totals, weighted = {}, {}
    batches = users = invalid = emitted = 0
    for batch in DataLoader(examples, batch_size=settings["batch_size"], collate_fn=collate):
        with torch.autocast(
            device_type=device.type,
            enabled=use_amp and device.type == "cuda",
            dtype=torch.bfloat16 if use_bf16 else torch.float16,
        ):
            tokens = preference_beam_search(
                model,
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
                settings["beam_size"],
            )
        ranked = [[catalog.get(tuple(code), -1) for code in row] for row in tokens.cpu().tolist()]
        invalid += sum(item == -1 for row in ranked for item in row)
        emitted += sum(map(len, ranked))
        # Filtering compacts valid ranks. If none are valid, source retains the all-invalid row.
        ranked = [[item for item in row if item != -1] or row for row in ranked]
        metrics = rank_metrics(ranked, batch["targets"].tolist(), settings["topk"])
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
            weighted[key] = weighted.get(key, 0.0) + value * len(ranked)
        users += len(ranked)
        batches += 1
    model.train()  # Source evaluate restores train mode (including encoder after first eval).
    return {
        **{key: value / batches for key, value in totals.items()},
        **{f"user_weighted_{key}": value / users for key, value in weighted.items()},
        "invalid_sid_rate": invalid / emitted,
    }
