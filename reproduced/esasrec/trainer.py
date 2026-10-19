"""FP32 Adam training with the author's validation Recall@10 selection."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sidrec.experiments.local import write_json

from .data import collate_validation
from .evaluator import validate
from .model import sampled_softmax


def fit(
    model: torch.nn.Module,
    loader: DataLoader,
    data: dict,
    config: dict,
    output: Path,
    data_hash: str,
    report: Callable[[int, dict[str, float]], None],
) -> dict:
    settings = config["training"]
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings["lr"], betas=tuple(settings["betas"]), eps=1e-8
    )
    device = next(model.parameters()).device
    validation_loader = DataLoader(
        data["validation"],
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=0,
        collate_fn=partial(
            collate_validation,
            length=config["model"]["max_history"],
            items=len(data["item_ids"]),
            negatives=settings["negatives"],
        ),
    )
    # Lightning creates the first train iterator before on_train_start Xavier.
    # Sanity validation is isolated by Lightning's isolate_rng(), so no RNG burn.
    iterator = iter(loader)
    model.initialize_training_weights()
    best, stale, best_epoch, step = -float("inf"), 0, 0, 0
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        loss_total, examples = 0.0, 0
        if epoch > 1:
            iterator = iter(loader)
        for batch in iterator:
            batch = {name: value.to(device) for name, value in batch.items()}
            candidates = torch.cat([batch["y"].unsqueeze(-1), batch["negatives"]], dim=-1)
            optimizer.zero_grad(set_to_none=True)
            loss = sampled_softmax(model(batch["x"], candidates), batch["y"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite sampled-softmax loss")
            loss.backward()
            optimizer.step()
            loss_total += float(loss.detach()) * len(batch["x"])
            examples += len(batch["x"])
            step += 1
        metrics, validation_loss = validate(model, validation_loader, config["evaluation"])
        report(
            epoch,
            {
                "train/loss": loss_total / examples,
                "val/loss": validation_loss,
                **{f"val/{k}": v for k, v in metrics.items()},
            },
        )
        # Author RecallCallback reduces binary hits in float32.
        value = float(torch.tensor(metrics[settings["selection_metric"]], dtype=torch.float32))
        if value > best:
            best, stale, best_epoch = value, 0, epoch
            torch.save(
                {
                    "format": "sidrec_esasrec_v1",
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": config,
                    "item_ids": data["item_ids"],
                    "data_sha256": data_hash,
                    "epoch": epoch,
                    "step": step,
                    "validation_metrics": metrics,
                },
                output / "best.pt",
            )
        else:
            stale += 1
        if stale >= settings["patience"]:
            break
    summary = {"epochs": epoch, "steps": step, "best_epoch": best_epoch, "best_value": best}
    write_json(output / "training.json", summary)
    return summary
