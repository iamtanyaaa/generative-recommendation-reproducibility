"""Single-device training with exact update budgets and validation-only selection."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader


def train(
    model: nn.Module,
    batches: DataLoader,
    settings: dict,
    device: torch.device,
    validate: Callable[[], dict[str, float]],
    save_best: Callable[[int, dict[str, float]], None],
    report: Callable[[int, dict[str, float]], None],
) -> dict:
    """Optimize trainable parameters only; callback owns checkpoint storage/reporting.

    The author profile uses fixed-divisor accumulation (including short tails),
    a step-defined epoch count and patience measured in epochs.
    The checkpoint callback never observes test metrics.
    """
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters or not len(batches):
        raise ValueError("Training requires parameters and nonempty batches")
    for key in (
        "max_updates",
        "max_epochs",
        "gradient_accumulation",
        "eval_every_epochs",
        "patience",
    ):
        if settings[key] < 1:
            raise ValueError(f"{key} must be positive")
    if not 0 <= settings["warmup_ratio"] < 1:
        raise ValueError("warmup_ratio must be in [0,1)")
    optimizer = torch.optim.AdamW(
        parameters, lr=settings["lr"], weight_decay=settings["weight_decay"]
    )
    planned = settings["max_updates"]
    warmup = int(planned * settings["warmup_ratio"])

    def rate(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, planned - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    step, best = 0, -math.inf
    best_metrics: dict[str, float] = {}
    epochs = math.ceil(planned * settings["gradient_accumulation"] / len(batches))
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        iterator = iter(batches)
        while step < planned:
            group = list(itertools.islice(iterator, settings["gradient_accumulation"]))
            if not group:
                break
            optimizer.zero_grad(set_to_none=True)
            losses: dict[str, float] = {}
            for batch in group:
                batch = {key: value.to(device) for key, value in batch.items()}
                output = model(batch)
                if not torch.isfinite(output.loss):
                    raise FloatingPointError("Non-finite training loss")
                fraction = 1 / settings["gradient_accumulation"]
                (output.loss * fraction).backward()
                for name in (
                    "loss",
                    "token_loss",
                    "item_loss",
                    "his_mask_loss",
                    "target_mask_loss",
                ):
                    if hasattr(output, name):
                        losses[f"train/{name}"] = (
                            losses.get(f"train/{name}", 0.0)
                            + float(getattr(output, name).detach()) * fraction
                        )
            torch.nn.utils.clip_grad_norm_(
                parameters, settings["max_grad_norm"], error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            step += 1
            report(step, {**losses, "train/lr": scheduler.get_last_lr()[0]})
        if epoch % settings["eval_every_epochs"] == 0 or epoch == epochs:
            model.eval()
            metrics = validate()
            score = metrics["ndcg@5"]
            if not math.isfinite(score):
                raise FloatingPointError("Non-finite validation score")
            report(step, {f"validation/{key}": value for key, value in metrics.items()})
            if score > best:
                best, best_metrics = score, metrics
                best_epoch = epoch
                save_best(step, metrics)
            if epoch - best_epoch >= settings["patience"]:
                break
        if step == planned:
            break
    return dict(updates=step, epochs=epoch, best_validation=best_metrics)
