"""Prepare S3Rec sequences, train eSASRec, or evaluate its selected checkpoint."""

from __future__ import annotations

import argparse
import gzip
import json
from functools import partial
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from sidrec.experiments.cli import add_reporting_arguments
from sidrec.experiments.local import initialize, reporting, save_selected_metrics, write_json

from .data import TrainingExamples, collate, prepare
from .evaluator import evaluate
from .model import ESASRec
from .trainer import fit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    add_reporting_arguments(parser)
    args = parser.parse_args()
    required = {
        "prepare": {"config", "source"},
        "train": {"config", "data"},
        "evaluate": {"checkpoint", "data"},
    }[args.command]
    supplied = {name for name in ("config", "source", "data", "checkpoint") if getattr(args, name)}
    if supplied != required:
        parser.error(f"{args.command} requires exactly {sorted(required)}")
    checkpoint = (
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if args.checkpoint
        else None
    )
    if checkpoint and checkpoint.get("format") != "sidrec_esasrec_v1":
        raise ValueError("Expected an eSASRec checkpoint")
    config = checkpoint["config"] if checkpoint else yaml.safe_load(args.config.read_text())
    if config["profile"] not in {"esasrec_author_beauty_loo", "esasrec_author_beauty_loo_d64"}:
        raise ValueError("Expected an explicit author eSASRec Beauty LOO profile")
    if config["training"]["precision"] != "float32":
        raise ValueError("The author eSASRec port requires FP32")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    output = args.output_dir
    inputs = initialize(
        config,
        output,
        {name: getattr(args, name) for name in supplied - {"config"}},
        args.device,
        Path(__file__).parent,
    )
    environment = json.loads((output / "environment.json").read_text())
    write_json(
        output / "environment.json",
        {**environment, "compute_dtype": "float32", "autocast": False, "tf32": False},
    )
    if args.command == "prepare":
        if inputs["source"]["sha256"] != config["data"]["source_sha256"]:
            raise ValueError("Source sequences differ from the pinned author Beauty file")
        data = prepare(args.source, config["model"]["max_history"])
        (output / "dataset.json.gz").write_bytes(
            gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
        )
        write_json(
            output / "manifest.json",
            {"inputs": inputs, "stats": data["stats"], "protocol": config["data"]},
        )
        return
    with gzip.open(args.data, "rt") if args.data.suffix == ".gz" else args.data.open() as stream:
        data = json.load(stream)
    if data.get("format") != "esasrec_s3rec_loo_v1":
        raise ValueError("Expected author S3Rec LOO data, not SID-Repro splits")
    if data["max_history"] != config["model"]["max_history"]:
        raise ValueError("Prepared training truncation differs from model max_history")
    data_hash = inputs["data"]["sha256"]
    if checkpoint and (
        checkpoint["data_sha256"] != data_hash or checkpoint["item_ids"] != data["item_ids"]
    ):
        raise ValueError("Checkpoint data or catalog differs")
    model = ESASRec(len(data["item_ids"]), config["model"]).to(args.device)
    report_config = {
        **config,
        "clearml_upload_selected_checkpoint": args.command == "train"
        and config.get("clearml_upload_selected_checkpoint", False),
    }
    with reporting(report_config, output, not args.no_clearml, args.command) as report:
        if args.command == "train":
            loader = DataLoader(
                TrainingExamples(data["train"]),
                batch_size=config["training"]["batch_size"],
                shuffle=True,
                num_workers=0,
                collate_fn=partial(
                    collate,
                    length=config["model"]["max_history"],
                    items=len(data["item_ids"]),
                    negatives=config["training"]["negatives"],
                ),
            )
            fit(model, loader, data, config, output, data_hash, report)
            checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        validation = evaluate(model, data["validation"], config["evaluation"], split="validation")
        test = evaluate(model, data["test"], config["evaluation"], split="test")
        report(checkpoint["epoch"], {f"test/{k}": v for k, v in test.items()})
        write_json(
            output / "metrics.json",
            {"validation": validation, "test": test, "stats": data["stats"]},
        )
        save_selected_metrics(
            output,
            output / "best.pt" if args.command == "train" else args.checkpoint,
            validation,
            test,
            {"metric": config["training"]["selection_metric"], "epoch": checkpoint["epoch"]},
        )


if __name__ == "__main__":
    main()
