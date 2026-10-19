"""T5/AE training with native AdamW, accumulation, cosine warmup and loss selection."""

import math
import os
from collections.abc import Callable
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import (
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    get_cosine_schedule_with_warmup,
)

from .data import collate
from .model import T54Rec


def fit(
    model: T54Rec,
    loader: DataLoader,
    validation_loader: DataLoader,
    settings: dict,
    save_best: Callable[[int, int, float], None],
    report: Callable[[int, dict[str, float]], None],
) -> dict:
    """Select by held-out CE+reconstruction loss, without accessing test labels.

    One device accumulates the source global batch. A final validation is added
    when a run ends between evaluation intervals, so short runs save a checkpoint.
    """
    batch, micro = settings["batch_size"], settings["micro_batch_size"]
    if micro < 1 or batch < micro or batch % micro:
        raise ValueError("batch_size must be a positive multiple of micro_batch_size")
    if (
        min(
            settings["num_epochs"],
            settings["eval_steps"],
            settings["early_stopping_patience"],
            len(loader),
            len(validation_loader),
        )
        < 1
    ):
        raise ValueError("Invalid training/evaluation budget")
    device = next(model.parameters()).device
    precision = settings["precision"]
    if precision not in ("float32", "float16", "bfloat16") or (
        precision != "float32" and device.type != "cuda"
    ):
        raise ValueError("Use float32 for CPU; mixed precision requires CUDA")
    dtype = torch.float16 if precision == "float16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "float16")
    # HF Trainer excludes biases and LayerNorm weights from weight decay.
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (no_decay if name.endswith("bias") or "layer_norm" in name else decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": settings["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=settings["learning_rate"],
        betas=tuple(settings["betas"]),
        eps=settings["adam_epsilon"],
    )
    accumulation = batch // micro
    total_steps = math.ceil(len(loader) / accumulation) * settings["num_epochs"]
    scheduler = get_cosine_schedule_with_warmup(optimizer, settings["warmup_steps"], total_steps)
    best, stalled, step, best_step = math.inf, 0, 0, 0
    for epoch in range(1, settings["num_epochs"] + 1):
        model.train()
        iterator = iter(loader)
        while group := list(islice(iterator, accumulation)):
            optimizer.zero_grad(set_to_none=True)
            train_loss = 0.0
            for batch_tensors in group:
                with torch.autocast(device.type, dtype=dtype, enabled=precision != "float32"):
                    loss = model(*(tensor.to(device) for tensor in batch_tensors)).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite SETRec loss")
                train_loss += loss.item() / len(group)
                scaler.scale(loss / len(group)).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["max_grad_norm"])
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            step += 1
            if step % settings["logging_steps"] == 0 or step == total_steps:
                report(
                    step,
                    {
                        "train/loss": train_loss,
                        "train/epoch": epoch,
                        "train/lr": optimizer.param_groups[0]["lr"],
                    },
                )
            if step % settings["eval_steps"] and step != total_steps:
                continue
            model.eval()
            total, count = 0.0, 0
            with torch.no_grad():
                for batch_tensors in validation_loader:
                    with torch.autocast(device.type, dtype=dtype, enabled=precision != "float32"):
                        loss = model(*(tensor.to(device) for tensor in batch_tensors)).loss
                    total += loss.item() * len(batch_tensors[0])
                    count += len(batch_tensors[0])
            validation_loss = total / count
            if not math.isfinite(validation_loss):
                raise FloatingPointError("Non-finite SETRec validation loss")
            if validation_loss < best:
                best, stalled, best_step = validation_loss, 0, step
                save_best(epoch, step, validation_loss)
            else:
                stalled += 1
            report(step, {"validation/loss": validation_loss})
            model.train()
            if stalled >= settings["early_stopping_patience"]:
                return {
                    "updates": step,
                    "best_step": best_step,
                    "best_loss": best,
                    "stop_reason": "patience",
                }
    return {
        "updates": step,
        "best_step": best_step,
        "best_loss": best,
        "stop_reason": "epoch_budget",
    }


def fit_author(model, loader, validation_loader, settings, save_best, report, output: Path):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != settings["world_size"]:
        raise ValueError(f"Author profile requires {settings['world_size']} ranks, got {world}")
    denominator = settings["micro_batch_size"] * world
    if settings["batch_size"] % denominator:
        raise ValueError("Global batch must be divisible by the per-rank batch times world size")

    def collator(batch):
        inputs, mask, labels = collate(batch, model.n_query)
        return {"inputs": inputs, "inputs_mask": mask, "labels": labels[:, None]}

    class Curves(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if state.is_world_process_zero:
                report(
                    state.global_step,
                    {
                        f"validation/{key[5:]}"
                        if key.startswith("eval_")
                        else f"train/{key}": value
                        for key, value in (logs or {}).items()
                        if isinstance(value, (int, float))
                    },
                )

    class BinaryTrainer(Trainer):
        def _save(self, output_dir=None, state_dict=None):
            # The released Trainer writes a torch state dict. Current Trainer
            # always uses safetensors, which rejects T54Rec's shared tensors.
            folder = Path(output_dir or self.args.output_dir)
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(
                self.model.state_dict() if state_dict is None else state_dict,
                folder / "pytorch_model.bin",
            )
            torch.save(self.args, folder / "training_args.bin")

    trainer = BinaryTrainer(
        model=model,
        train_dataset=loader.dataset,
        eval_dataset=validation_loader.dataset,
        data_collator=collator,
        args=TrainingArguments(
            output_dir=str(output / "trainer"),
            per_device_train_batch_size=settings["micro_batch_size"],
            gradient_accumulation_steps=settings["batch_size"] // denominator,
            per_device_eval_batch_size=settings["validation_batch_size"],
            warmup_steps=settings["warmup_steps"],
            num_train_epochs=settings["num_epochs"],
            learning_rate=settings["learning_rate"],
            fp16=settings["precision"] == "float16",
            use_cpu=not next(model.parameters()).is_cuda,
            logging_steps=settings["logging_steps"],
            optim="adamw_torch",
            eval_strategy="steps",
            save_strategy="steps",
            eval_steps=settings["eval_steps"],
            save_steps=settings["eval_steps"],
            lr_scheduler_type="cosine",
            save_total_limit=1,
            load_best_model_at_end=True,
            ddp_find_unused_parameters=False,
            train_sampling_strategy="random",
            report_to="none",
            # Released TrainingArguments uses default seed=42 and these AdamW defaults.
            seed=42,
        ),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=10), Curves()],
    )
    trainer.train()
    state = trainer.state
    if state.best_model_checkpoint is None:
        raise ValueError("Training ended before an author-scheduled validation/checkpoint")
    best_step = int(Path(state.best_model_checkpoint).name.split("-")[-1])
    best_epoch = next(
        row["epoch"]
        for row in state.log_history
        if row.get("step") == best_step and "eval_loss" in row
    )
    if state.is_world_process_zero:
        save_best(best_epoch, best_step, state.best_metric)
    return {
        "trainer": "transformers.Trainer",
        "world_size": world,
        "gradient_accumulation_steps": settings["batch_size"] // denominator,
        "steps": state.global_step,
        "best_step": best_step,
        "best_validation_loss": state.best_metric,
        "log_history": state.log_history,
    }
