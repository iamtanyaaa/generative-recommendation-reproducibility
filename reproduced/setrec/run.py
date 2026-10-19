"""Prepare data/features, train SETRec, or evaluate an explicit saved checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import set_seed

from sidrec.data.sid_repro import (
    evaluation_rows,
    preparation_inputs,
    prepare,
    statistics,
    validate_splits,
)
from sidrec.experiments.cli import add_reporting_arguments
from sidrec.experiments.huggingface import download_model, model_spec
from sidrec.experiments.local import (
    checksum,
    initialize,
    reporting,
    save_selected_metrics,
    write_json,
)

from .data import TrainingExamples, collate, history_batch
from .evaluator import evaluate_native_catalog, select_beta
from .model import create_model
from .retrieval import cached_scores, prepare_catalog
from .semantics import build_embeddings, import_features, load_embeddings
from .trainer import fit, fit_author


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "build-embeddings", "import-features", "train", "evaluate")
    )
    for name in (
        "config",
        "source",
        "data",
        "cf",
        "semantics",
        "encoder",
        "base-model",
        "checkpoint",
    ):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    add_reporting_arguments(parser)
    args = parser.parse_args()
    required = {
        "prepare": {"config", "source"},
        "build-embeddings": {"config", "source", "encoder", "data"},
        "import-features": {"config", "cf", "semantics", "data"},
        "train": {"config", "data", "cf", "semantics"},
        "evaluate": {"checkpoint", "data", "cf", "semantics"},
    }[args.command]
    optional = {"base_model"} if args.command in ("train", "evaluate") else set()
    supplied = {
        name
        for name in (
            "config",
            "source",
            "data",
            "cf",
            "semantics",
            "encoder",
            "base_model",
            "checkpoint",
        )
        if getattr(args, name)
    }
    if not required <= supplied or supplied - required - optional:
        parser.error(f"{args.command} requires {sorted(required)}; optional: {sorted(optional)}")
    checkpoint = (
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if args.checkpoint
        else None
    )
    if checkpoint is not None and checkpoint.get("format") != "sidrec_setrec_v1":
        raise ValueError("Expected a checkpoint from this SETRec runner")
    config = checkpoint["config"] if checkpoint else yaml.safe_load(args.config.read_text())
    if config["profile"] != "setrec_sid_repro":
        raise ValueError("Expected a SETRec profile")
    if args.command in ("train", "evaluate") and args.base_model is None:
        spec = config.get("base_model") or model_spec("t5-small")
        args.base_model = download_model(**spec)
        config["base_model"] = spec
        supplied.add("base_model")
    output = args.output_dir
    author = args.command == "train" and config.get("training", {}).get("trainer") == "author_hf"
    rank = int(os.environ.get("RANK", "0"))
    if author:
        if int(os.environ.get("WORLD_SIZE", "1")) != config["training"]["world_size"]:
            raise ValueError("Launch the author profile with torchrun --nproc_per_node=4")
        args.device = f"cuda:{os.environ['LOCAL_RANK']}"
        torch.cuda.set_device(args.device)
        torch.distributed.init_process_group("nccl")
        set_seed(config["seed"])
        torch.backends.cudnn.enabled = False
        torch.backends.cuda.matmul.allow_tf32 = False
    if rank == 0:
        inputs = initialize(
            config,
            output,
            preparation_inputs(args.source, config["data"])
            if args.command == "prepare"
            else {name: getattr(args, name) for name in supplied - {"config"}},
            args.device,
            Path(__file__).parent,
            distributed=author,
        )
    if author:
        torch.distributed.barrier()
        if rank != 0:
            inputs = json.loads((output / "inputs.json").read_text())
            torch.set_num_threads(config["runtime"]["cpu_threads"])
    expected_inputs = config.get("author_provenance", {}).get("input_sha256", {})
    if args.command in {"train", "evaluate"} and any(
        inputs[name]["sha256"] != digest for name, digest in expected_inputs.items()
    ):
        raise ValueError("Delivered SETRec inputs differ from the pinned author profile")
    if args.command == "prepare":
        data = prepare(args.source, config["data"])
        write_json(output / "dataset.json", data)
        write_json(
            output / "manifest.json",
            {
                "origin": data["origin"],
                "settings": config["data"],
                "inputs": inputs,
                "stats": statistics(data),
                "dataset_sha256": checksum(output / "dataset.json"),
            },
        )
        return
    data = json.loads(args.data.read_text())
    validate_splits(data)
    data_hash = inputs["data"]["sha256"]
    if args.command == "import-features":
        import_features(args.cf, args.semantics, data, data_hash, output)
        return
    if args.command == "build-embeddings":
        build_embeddings(args.source, args.encoder, data, config["semantics"], output, args.device)
        return
    signatures = {
        name: inputs[name]["sha256"] for name in ("data", "cf", "semantics", "base_model")
    }
    if checkpoint and (
        checkpoint["input_sha256"] != signatures or checkpoint["item_ids"] != data["item_ids"]
    ):
        raise ValueError("Checkpoint and data/features/backbone inputs differ")
    cf = load_embeddings(args.cf, data["item_ids"], data_sha256=data_hash)
    semantics = load_embeddings(args.semantics, data["item_ids"])
    model = create_model(
        {**config["model"], "author_loss": author},
        cf,
        semantics,
        args.base_model,
        args.device,
        author_device_map=author,
    )
    if author:
        devices = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(
            devices,
            {
                "rank": rank,
                "local_rank": int(os.environ["LOCAL_RANK"]),
                "device": args.device,
                "name": torch.cuda.get_device_name(args.device),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
            },
        )
        if rank == 0:
            write_json(
                output / "distributed.json",
                {
                    "backend": torch.distributed.get_backend(),
                    "devices": devices,
                    "global_batch_size": config["training"]["batch_size"],
                    "per_rank_batch_size": config["training"]["micro_batch_size"],
                    "gradient_accumulation_steps": 1,
                },
            )
    n_query = config["model"]["n_query"]
    evaluation = config["evaluation"]

    def measure(split: str, beta: float) -> tuple[dict, dict]:
        histories, targets = evaluation_rows(data, split)

        def score(rows: list[list[int]]) -> torch.Tensor:
            ids, mask = history_batch(
                rows,
                evaluation["max_history"],
                n_query,
                args.device,
                minimum_length=evaluation.get("minimum_history_length", 2),
            )
            return cached_scores(model, ids, mask, beta)

        groups = None
        if evaluation["warm_cold"]:
            warm = {item for row in data["train"] for item in row}
            groups = {"warm": sorted(warm), "cold": sorted(set(range(1, model.m_item + 1)) - warm)}
        metrics, timing = evaluate_native_catalog(
            score,
            histories,
            targets,
            topk=evaluation["topk"],
            batch_size=evaluation["batch_size"],
            groups=groups,
        )
        return metrics, timing

    context = (
        reporting(config, output, not args.no_clearml, args.command)
        if rank == 0
        else nullcontext(lambda *_: None)
    )
    with context as report:
        if args.command == "train":
            # Native HF Trainer resets training RNG after model construction.
            # Keep training/dropout/shuffle independent of initialization's RNG consumption.
            set_seed(config["seed"])
            settings = config["training"]
            batch_collator = partial(collate, n_query=n_query)
            loader = DataLoader(
                TrainingExamples(data["train"], config["max_history"]),
                batch_size=settings["micro_batch_size"],
                shuffle=True,
                collate_fn=batch_collator,
                num_workers=0,
            )
            histories, targets = evaluation_rows(data, "validation")
            validation = [(history, labels[0] - 1) for history, labels in zip(histories, targets)]
            random.Random(config["seed"]).shuffle(validation)
            validation = validation[: settings["val_set_size"]]
            validation_loader = DataLoader(
                validation,
                batch_size=settings["validation_batch_size"],
                collate_fn=batch_collator,
                num_workers=0,
            )

            def save_best(epoch: int, step: int, loss: float) -> None:
                torch.save(
                    {
                        "format": "sidrec_setrec_v1",
                        "config": config,
                        "model_state": model.state_dict(),
                        "input_sha256": signatures,
                        "item_ids": data["item_ids"],
                        "epoch": epoch,
                        "step": step,
                        "validation_loss": loss,
                    },
                    output / "best.pt",
                )

            if author:
                summary = fit_author(
                    model, loader, validation_loader, settings, save_best, report, output
                )
                torch.distributed.barrier()
                if rank != 0:
                    torch.distributed.destroy_process_group()
                    return
                shutil.rmtree(output / "trainer")
            else:
                summary = fit(model, loader, validation_loader, settings, save_best, report)
            write_json(output / "training.json", summary)
            checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        model.eval()
        prepare_catalog(model)
        if next(model.parameters()).is_cuda:
            torch.cuda.synchronize()
        if args.command == "train":
            beta = evaluation["beta"]
            if beta is None:
                selection_split = evaluation.get("beta_selection_split", "validation")

                def beta_metrics(value):
                    values = measure(selection_split, value)[0]
                    if evaluation.get("beta_round_digits") is not None:
                        values = {
                            name: round(number, evaluation["beta_round_digits"])
                            for name, number in values.items()
                        }
                    return values

                beta, sweep = select_beta(
                    evaluation["beta_candidates"],
                    evaluation["selection_metric"],
                    beta_metrics,
                )
                write_json(
                    output / "beta_selection.json",
                    {"split": selection_split, "results": sweep, "beta": beta},
                )
            checkpoint["beta"] = beta
            torch.save(checkpoint, output / "best.pt")
        beta = checkpoint["beta"]
        validation_metrics, _ = measure("validation", beta)
        metrics, timing = measure("test", beta)
        write_json(
            output / "metrics.json",
            {
                "profile": config["profile"],
                "origin": data["origin"],
                "checkpoint_step": checkpoint["step"],
                "beta": beta,
                **{name: round(value, 4) for name, value in metrics.items()},
            },
        )
        write_json(output / "timing.json", timing)
        save_selected_metrics(
            output,
            output / "best.pt" if args.command == "train" else args.checkpoint,
            validation_metrics,
            metrics,
            {
                "metric": "validation_loss",
                "step": checkpoint["step"],
                "beta": beta,
                "beta_selection_split": evaluation.get("beta_selection_split", "validation"),
            },
        )
        report(checkpoint["step"], {f"test/{name}": value for name, value in metrics.items()})

    if author:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
