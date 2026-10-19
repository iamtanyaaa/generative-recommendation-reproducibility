"""Run the Preference Discerning TIGER recipe with artifacts outside the checkout."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from sidrec.experiments.cli import add_reporting_arguments
from sidrec.experiments.local import finish_task, start_task

from .data import prepare_preference
from .prepare import build_preference_sids, embed
from .trainer import train_preference


def load_config(path: Path, dataset: str) -> dict:
    """Resolve one declared dataset; unsupported protocol choices fail explicitly."""
    config = yaml.safe_load(path.read_text())
    config["dataset"] = {"name": dataset, **config["datasets"][dataset]}
    if config["profile"] != "tiger_preference_discerning":
        raise ValueError("Unsupported TIGER profile")
    for group, overrides in config["dataset"].get("overrides", {}).items():
        config[group].update(overrides)
    if (
        config["training"]["optimizer"] != "adamw"
        or config["training"]["selection_metric"] != "ndcg@10"
        or config["user_buckets"] != 0
    ):
        raise ValueError("Unsupported Preference Discerning training/token protocol")
    if (
        min(config["evaluation"]["topk"]) < 1
        or max(config["evaluation"]["topk"]) > config["evaluation"]["beam_size"]
    ):
        raise ValueError("Evaluation topk must fit the beam")
    for group, keys in {
        "rqvae_training": ["epochs", "batch_size", "checkpoint_every"],
        "training": ["batch_size", "warmup_steps", "eval_every_epochs"],
        "evaluation": ["batch_size", "beam_size"],
    }.items():
        if any(config[group][key] < 1 for key in keys):
            raise ValueError(f"Positive settings required in {group}")
    return config


def main() -> None:
    """One command can prepare, embed, build SIDs, train and evaluate an experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["all", "prepare", "embed", "build-sids", "train", "evaluate"]
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", choices=["beauty", "sports", "toys"], required=True)
    for name in ("reviews", "metadata", "encoder", "data-dir", "embeddings", "sids", "checkpoint"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    add_reporting_arguments(parser)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    required = {
        "all": ["reviews", "metadata"],
        "prepare": ["reviews", "metadata"],
        "embed": ["data_dir"],
        "build-sids": ["embeddings"],
        "train": ["data_dir", "sids"],
        "evaluate": ["data_dir", "sids", "checkpoint"],
    }[args.stage]
    for name in required:
        path = getattr(args, name)
        if path is None or not path.exists():
            parser.error(f"Missing input --{name.replace('_', '-')}")
    if args.encoder is not None and not args.encoder.is_dir():
        parser.error("--encoder must point to a local Sentence-T5 directory")
    if args.checkpoint and args.stage not in ("train", "evaluate", "build-sids"):
        parser.error("--checkpoint is only for stage-specific resume/evaluation")
    if args.output_dir.is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Outputs must stay outside the code checkout")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use a new output directory; resume takes the old checkpoint as input")
    config = load_config(args.config, args.dataset)
    if args.no_clearml:
        config["clearml_project"] = None
    if args.device:
        config["device"] = args.device
    if config["device"] == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; select --device cpu explicitly")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This launcher currently supports one process")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Source preprocessing reseeds NumPy/Python to 12345, leaving torch at run seed.
    random.seed(12345)
    np.random.seed(12345)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    torch.use_deterministic_algorithms(True)
    device = torch.device(config["device"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "inputs.json").write_text(
        json.dumps(
            {key: str(value) for key, value in vars(args).items() if isinstance(value, Path)},
            indent=2,
        )
    )
    (args.output_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (args.output_dir / "environment.json").write_text(
        json.dumps(
            {
                "python": sys.version,
                "torch": torch.__version__,
                "transformers": __import__("transformers").__version__,
                "cuda": torch.version.cuda,
                "model_dtype": "float32",
                "autocast": "decoder CUDA bfloat16 if supported, else float16",
                "tf32": False,
            },
            indent=2,
        )
    )
    task = start_task(
        config,
        args.output_dir,
        f"tiger_{args.dataset}_{args.stage}_{config['seed']}",
        config.get("clearml_project"),
    )
    failed = False

    def report(name: str, value: float, step: int) -> None:
        record = json.dumps({"series": name, "value": float(value), "step": step})
        print(record, flush=True)
        with (args.output_dir / "metrics.jsonl").open("a") as stream:
            stream.write(record + "\n")
        if task:
            title, series = name.split("/", 1)
            task.get_logger().report_scalar(
                title=title, series=series, value=float(value), iteration=step
            )

    try:
        if args.stage in ("prepare", "all"):
            args.data_dir = args.output_dir / "processed"
            prepare_preference(
                args.reviews, args.metadata, args.data_dir, config["data"], config["dataset"]
            )
        if args.stage in ("embed", "all"):
            args.embeddings = embed(
                args.data_dir / "catalog.json", args.encoder, args.output_dir, config, str(device)
            )
        if args.stage in ("build-sids", "all"):
            args.sids = build_preference_sids(
                args.embeddings, args.output_dir, config, device, report, args.checkpoint
            )
        if args.stage in ("train", "evaluate", "all"):
            train_preference(
                args.sids,
                args.data_dir,
                args.output_dir,
                config,
                device,
                report,
                args.checkpoint,
                args.stage == "evaluate",
            )
    except BaseException:
        failed = True
        raise
    finally:
        finish_task(
            task,
            args.output_dir,
            failed=failed,
            upload_checkpoint=config.get("clearml_upload_selected_checkpoint", False),
        )


if __name__ == "__main__":
    main()
