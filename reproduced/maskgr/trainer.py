"""Native masking and loss used by the training loop."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch

from sidrec.experiments.local import finish_task, save_selected_metrics, start_task

from .model import DiscreteDiffusionModule


def environment_versions() -> dict[str, str | None]:
    """Record runtime versions without requiring optional remote reporting."""
    versions = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "accelerate")}
    try:
        versions["clearml"] = importlib.metadata.version("clearml")
    except importlib.metadata.PackageNotFoundError:
        versions["clearml"] = None
    versions["python"] = sys.version
    return versions


def training_loss(model: DiscreteDiffusionModule, batch: tuple) -> torch.Tensor | None:
    """Use native random masking/weighted loss; empty-mask batches have no update."""
    from .data import move_batch

    inputs, labels, fractions = model.mask_input_and_labels(*move_batch(batch, model.device))
    if labels.labels["sequence_data"].numel() == 0:
        return None
    _, loss = model.model_step(inputs, labels, fractions)
    return loss


def backward_batch(
    model: DiscreteDiffusionModule, batch: tuple, micro_batch_size: int
) -> float | None:
    """Accumulate one effective batch, including its exact loss denominator.

    Draw corruption once before splitting. This preserves the full-batch objective
    even when sequences have different lengths or a microbatch has no masks.
    The caller owns zero_grad, clipping and the single optimizer/scheduler update.
    """
    from .data import SequentialModelInputData, SequentialModuleLabelData, move_batch

    inputs, labels, fractions = model.mask_input_and_labels(*move_batch(batch, model.device))
    locations = labels.label_location["sequence_data"]
    if not len(locations):
        return None
    tokens = inputs.transformed_sequences["sequence_data"]
    per_example = model.loss_function.reduction == "example_mean"
    denominator = len(tokens) if per_example else (1 / fractions[locations[:, 0]]).sum().item()
    total = 0.0
    for start in range(0, len(tokens), micro_batch_size):
        stop = min(start + micro_batch_size, len(tokens))
        selected = (locations[:, 0] >= start) & (locations[:, 0] < stop)
        if not selected.any():
            continue
        local_locations = locations[selected].clone()
        local_locations[:, 0] -= start
        local_batch = (
            SequentialModelInputData(transformed_sequences={"sequence_data": tokens[start:stop]}),
            SequentialModuleLabelData(
                labels={"sequence_data": labels.labels["sequence_data"][selected]},
                label_location={"sequence_data": local_locations},
            ),
        )
        local_denominator = (
            stop - start if per_example else (1 / fractions[locations[selected, 0]]).sum().item()
        )
        _, loss = model.model_step(
            *move_batch(local_batch, model.device), fractions[start:stop].to(model.device)
        )
        loss = loss * (local_denominator / denominator)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite MaskGR loss")
        loss.backward()
        total += loss.detach().item()
    return total


def run(args: argparse.Namespace, config: dict) -> None:
    """Own orchestration and reporting; call imported model computations directly."""
    import torch
    import yaml
    from accelerate.utils import set_seed
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, Subset

    from reproduced.maskgr.data import (
        SequenceDataset,
        collate,
        load_catalog,
        move_batch,
        sequence_sha256,
    )
    from reproduced.maskgr.distributed import TrainingObjective, TrainingStream
    from reproduced.maskgr.evaluator import evaluate
    from reproduced.maskgr.model import create_model
    from reproduced.maskgr.scheduler import WarmupLinearScheduler

    set_seed(config["seed"])
    runtime = config.get("runtime", {})
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = runtime.get("deterministic", True)
    torch.set_float32_matmul_precision(runtime.get("float32_matmul_precision", "highest"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    distributed = world_size > 1
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if distributed and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    expected_world = config["training"].get("world_size")
    if args.stage == "train" and expected_world is not None and world_size != expected_world:
        raise ValueError(f"This profile requires {expected_world} processes, got {world_size}")
    settings = config["model"]
    item_ids, sids = load_catalog(args.sids, settings["num_positions"], settings["vocab_size"])
    source = json.loads((Path(__file__).resolve().parents[1] / "sources.json").read_text())[
        "maskgr"
    ]
    identity = {
        "model_config": settings,
        "sid_sha256": hashlib.sha256(args.sids.read_bytes()).hexdigest(),
        "source_commit": source["commit"],
    }
    checkpoint = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError("Checkpoint does not match the model configuration or SID artifact")
    loaders = {}
    for split, path in [
        ("train", args.train_data),
        ("val", args.validation_data),
        ("test", args.test_data),
    ]:
        if path is not None:
            dataset = SequenceDataset(path, item_ids, sids, config["max_tokens"])
            native_stream = (
                split == "train" and config["training"].get("data_order") == "author_stream"
            )
            if native_stream:
                shard_path = getattr(args, "train_shards", None)
                if config["training"].get("require_shards") and shard_path is None:
                    raise ValueError(
                        "The author profile requires original --train-shards boundaries"
                    )
                shard_lengths = (
                    json.loads(shard_path.read_text())["shard_lengths"] if shard_path else None
                )
                if shard_path:
                    shard_manifest = json.loads(shard_path.read_text())
                    if shard_manifest["train_sha256"] != sequence_sha256(path):
                        raise ValueError("Training shard manifest does not match --train-data")
                dataset = TrainingStream(
                    dataset, rank, config["training"].get("shuffle_buffer", 128), shard_lengths
                )
            elif distributed and split != "train":
                dataset = Subset(dataset, range(rank, len(dataset), world_size))
            elif distributed:
                raise ValueError("DDP training requires the explicit author_stream profile")
            batch_size = config["training" if split == "train" else "evaluation"]["batch_size"]
            if split == "train" and distributed:
                batch_size = config["training"]["per_device_batch_size"]
                if batch_size * world_size != config["training"]["batch_size"]:
                    raise ValueError(
                        "Global training batch must equal per-device batch times world size"
                    )
            loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=split == "train" and not native_stream,
                num_workers=config["training"].get("num_workers", 0) if native_stream else 0,
                drop_last=config["training"]["drop_last"] if split == "train" else False,
                collate_fn=partial(
                    collate,
                    num_positions=settings["num_positions"],
                    vocab_size=settings["vocab_size"],
                    evaluate=split != "train",
                    max_tokens=config["max_tokens"],
                ),
            )
    if (
        "train" in loaders
        and not isinstance(loaders["train"].dataset, TrainingStream)
        and len(loaders["train"]) == 0
    ):
        raise ValueError(
            "No full training batch; reduce batch_size or explicitly disable drop_last"
        )
    model = create_model(config, sids).to(device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
    objective = TrainingObjective(model)
    if distributed and args.stage == "train":
        objective = DistributedDataParallel(
            objective,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    resolved = {
        **config,
        "inputs": {key: str(value) for key, value in vars(args).items()},
        **identity,
        "world_size": world_size,
    }
    if rank == 0:
        (args.output_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(resolved, sort_keys=True)
        )
    versions = environment_versions()
    if rank == 0:
        (args.output_dir / "environment.json").write_text(json.dumps(versions, indent=2) + "\n")
    task = (
        start_task(
            resolved,
            args.output_dir,
            f"{config['run_name']}_{args.stage}",
            config.get("clearml_project"),
        )
        if rank == 0
        else None
    )
    failed = False

    def report(values: dict, step: int) -> None:
        if rank != 0:
            return
        record = json.dumps({"step": step, **values}, allow_nan=False)
        print(record, flush=True)
        with (args.output_dir / "metrics.jsonl").open("a") as stream:
            stream.write(record + "\n")
        if task:
            for key, value in values.items():
                title, _, series = key.partition("/")
                task.get_logger().report_scalar(
                    title=title, series=series or title, value=value, iteration=step
                )

    def evaluate_fixed(split: str) -> dict[str, float]:
        # Native top-prob selection samples positions. Isolate evaluation RNG from training.
        devices = [device.index or torch.cuda.current_device()] if device.type == "cuda" else []
        isolated = config["evaluation"].get("isolate_rng", True)
        with torch.random.fork_rng(devices=devices) if isolated else nullcontext():
            if isolated:
                torch.manual_seed(config["seed"])
            return evaluate(
                model,
                loaders[split],
                config["evaluation"]["topk"],
                config["evaluation"].get("metric_semantics", "release"),
                distributed=distributed,
            )

    step, skipped = 0, 0
    try:
        if args.stage == "train":
            training = config["training"]
            optimizer = torch.optim.AdamW(model.parameters(), **training["optimizer"])
            scheduler = WarmupLinearScheduler(
                optimizer, scheduler_steps=training["max_steps"], **training["scheduler"]
            )
            best, stale = -float("inf"), 0
            best_path = args.output_dir / "model.pt"
            while step < training["max_steps"] and stale < training["patience"]:
                previous_step = step
                for batch in loaders["train"]:
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    if distributed:
                        loss_tensor, has_labels = objective(*move_batch(batch, device))
                        active = torch.tensor(int(has_labels), device=device)
                        torch.distributed.all_reduce(active)
                        if active.item() == 0:
                            loss_tensor.backward()
                            loss = None
                        else:
                            finite = torch.tensor(
                                int(torch.isfinite(loss_tensor).item()), device=device
                            )
                            torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
                            if not finite.item():
                                raise FloatingPointError("Non-finite MaskGR loss on a DDP rank")
                            loss_tensor.backward()
                            loss_value = loss_tensor.detach().clone()
                            torch.distributed.all_reduce(loss_value)
                            loss = loss_value.item() / world_size
                    else:
                        loss = backward_batch(
                            model, batch, training.get("micro_batch_size", training["batch_size"])
                        )
                    if loss is None:
                        skipped += 1
                        continue
                    torch.nn.utils.clip_grad_norm_(model.parameters(), training["max_grad_norm"])
                    optimizer.step()
                    scheduler.step()
                    step += 1
                    if step % training["log_interval"] == 0 or step == 1:
                        memory = {}
                        if device.type == "cuda":
                            peak = torch.tensor(
                                [
                                    torch.cuda.max_memory_allocated(device),
                                    torch.cuda.max_memory_reserved(device),
                                ],
                                device=device,
                                dtype=torch.float64,
                            )
                            if distributed:
                                torch.distributed.all_reduce(
                                    peak, op=torch.distributed.ReduceOp.MAX
                                )
                            memory = {
                                "train/peak_allocated_gib": peak[0].item() / 2**30,
                                "train/peak_reserved_gib": peak[1].item() / 2**30,
                            }
                        report(
                            {
                                "train/loss": loss,
                                "train/lr": scheduler.get_last_lr()[0],
                                "train/skipped_empty_masks": skipped,
                                **memory,
                            },
                            step,
                        )
                    if step % training["validation_interval"] == 0 or step == training["max_steps"]:
                        metrics = evaluate_fixed("val")
                        report({f"val/{key}": value for key, value in metrics.items()}, step)
                        score = metrics[config["evaluation"]["selection_metric"]]
                        if score > best:
                            best, stale = score, 0
                            if rank == 0:
                                torch.save(
                                    {
                                        "model": model.state_dict(),
                                        "identity": identity,
                                        "step": step,
                                        "validation": metrics,
                                    },
                                    best_path,
                                )
                        else:
                            stale += 1
                    if step == training["max_steps"] or stale >= training["patience"]:
                        break
                if step == previous_step:
                    raise RuntimeError(
                        "An entire training pass had no masked labels; increase batch size"
                    )
            if distributed:
                torch.distributed.barrier()
            checkpoint = torch.load(best_path, map_location=device, weights_only=True)
            model.load_state_dict(checkpoint["model"])
        metrics = evaluate_fixed("test")
        report({f"test/{key}": value for key, value in metrics.items()}, checkpoint["step"])
        if rank == 0:
            (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        validation = evaluate_fixed("val") if "val" in loaders else checkpoint.get("validation", {})
        if rank == 0:
            save_selected_metrics(
                args.output_dir,
                best_path if args.stage == "train" else args.checkpoint,
                validation,
                metrics,
                {"metric": config["evaluation"]["selection_metric"], "step": checkpoint["step"]},
            )
    except BaseException:
        failed = True
        raise
    finally:
        if rank == 0:
            finish_task(task, args.output_dir, failed=failed)
        if distributed:
            torch.distributed.destroy_process_group()
