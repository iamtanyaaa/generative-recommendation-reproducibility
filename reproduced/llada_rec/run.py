"""Run native LLaDA-Rec with project dependencies and explicit external artifacts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import sys
from pathlib import Path

from sidrec.experiments.cli import add_reporting_arguments


def parse_args() -> argparse.Namespace:
    """Resolve external inputs for the selected stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build-sids", "train", "evaluate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sids", type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--item-ids", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cpu", action="store_true")
    add_reporting_arguments(parser)
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    repository = Path(__file__).resolve().parents[2]
    for path in (args.cache_dir, args.output_dir):
        if path.is_relative_to(repository):
            parser.error("Cache and output directories must be outside the source repository")
    required = ["config"]
    if args.stage == "build-sids":
        required += ["embeddings", "item_ids"]
        if args.sids or args.checkpoint:
            parser.error("build-sids takes embeddings, not SID files or a recommender checkpoint")
    else:
        required += ["sids"]
        if args.embeddings or args.item_ids:
            parser.error("train/evaluate take saved SIDs, not embeddings")
    if args.stage == "evaluate":
        required += ["checkpoint"]
    elif args.checkpoint:
        parser.error("--checkpoint is for evaluation only; resume training is not implemented")
    for name in required:
        path = getattr(args, name)
        if path is None or not path.is_file():
            parser.error(f"Missing input --{name.replace('_', '-')}: {path}")
    return args


def load_config(path: Path) -> dict:
    """Read one complete experiment YAML; never evaluate Python config expressions."""
    import yaml

    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    baseline = Path(__file__).resolve().parent
    reference = (
        baseline.parents[1] / "configs/experiments/reproduction/llada_rec_scientific_h8_w3p5.yaml"
    )
    required = yaml.safe_load(reference.read_text()).keys() - {"clearml_upload_selected_checkpoint"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Missing configuration keys: {sorted(missing)}")
    if (config["model"], config["dataset"], config["tokenizer_name"]) != (
        "LLaDARec",
        "AmazonReviews2023",
        "MultiHeadVQVAE",
    ):
        raise ValueError("This launcher supports LLaDARec / AmazonReviews2023 / MultiHeadVQVAE")
    if config["split"] != "last_out" or config["metadata"] != "sentence":
        raise ValueError("This reproduction profile requires last_out and sentence metadata")
    if config["mixed_precision"] not in ("no", "bf16"):
        raise ValueError("Use no or bf16: native gradient clipping does not unscale fp16 gradients")
    if config["steps"] is not None:
        raise ValueError("Use epochs: the native trainer does not stop at an exact step count")
    if not 1 <= config["eval_interval"] <= config["epochs"]:
        raise ValueError("Training must include at least one validation/checkpoint step")
    if config["vq_n_codebooks"] != 4 or not 1 <= config["gen_steps"] <= 4:
        raise ValueError("The native quantizer uses four heads; gen_steps must be in [1, 4]")
    sizes = config["vq_codebook_size"]
    if isinstance(sizes, list) and len(sizes) != 4:
        raise ValueError("Expected four codebook sizes")
    if config["vqvae_epoch"] < config["vqvae_verbose"] or config["vqvae_verbose"] < 1:
        raise ValueError("VQ training must include at least one checkpoint step")
    for topk, beams in (("topk", "num_beams"), ("val_topk", "val_num_beams")):
        if not config[topk] or min(config[topk]) < 1 or max(config[topk]) > config[beams]:
            raise ValueError(f"{topk} must contain positive K values no larger than {beams}")
    if config["val_metric"] not in {
        f"{m}@{k}" for m in config["metrics"] for k in config["val_topk"]
    }:
        raise ValueError("val_metric must be one of the configured validation metrics")
    return config


def checkpoint_identity(config: dict, dataset, sids: Path) -> dict:
    """Record non-parameter inputs that a state_dict alone cannot validate."""
    keys = (
        "activation_type",
        "bias_for_layer_norm",
        "block_type",
        "d_model",
        "mlp_ratio",
        "layer_norm_type",
        "max_item_seq_len",
        "n_heads",
        "n_kv_heads",
        "n_layers",
        "rope",
        "rope_theta",
        "weight_tying",
        "vq_n_codebooks",
        "vq_codebook_size",
    )
    return {
        "source_commit": config["source_commit"],
        "model_config": {key: config[key] for key in keys},
        "item2id": dataset.item2id,
        "sequence_sha256": hashlib.sha256(
            json.dumps(dataset.all_item_seqs, sort_keys=True).encode()
        ).hexdigest(),
        "sid_sha256": hashlib.sha256(sids.read_bytes()).hexdigest(),
    }


def export_checkpoint(task, output: Path, checkpoint: Path) -> None:
    """Upload the evaluated native checkpoint explicitly, before closing its task."""
    from sidrec.experiments.local import checksum, write_json

    selected = output / "selected_metrics.json"
    metadata = json.loads(selected.read_text())
    if (
        checkpoint.name != metadata["checkpoint"]["filename"]
        or checksum(checkpoint) != metadata["checkpoint"]["sha256"]
    ):
        raise ValueError("Selected checkpoint differs before ClearML export")
    files = {
        "selected_checkpoint": checkpoint,
        "selected_checkpoint_identity": checkpoint.with_suffix(".json"),
        "selected_metrics": selected,
    }
    for name, path in files.items():
        if path.exists():
            if not task.upload_artifact(name=name, artifact_object=path, wait_on_upload=True):
                raise RuntimeError(f"ClearML upload failed: {name}")
    write_json(output / "clearml.json", {"id": task.id, "url": task.get_output_log_web_page()})


def main() -> None:
    """Build SIDs, train/select a checkpoint, or evaluate without any fitting."""
    args = parse_args()
    config = load_config(args.config)
    if args.no_clearml:
        config["clearml_project"] = None
    baseline = Path(__file__).resolve().parent

    import torch
    import yaml
    from accelerate import Accelerator, DataLoaderConfiguration
    from accelerate.tracking import ClearMLTracker
    from accelerate.utils import DistributedDataParallelKwargs
    from torch.utils.data import DataLoader

    from reproduced.llada_rec.data import AmazonReviews2023, validate_cache
    from reproduced.llada_rec.model import create_model
    from reproduced.llada_rec.quantizer import EmbeddingTokenizer
    from reproduced.llada_rec.tokenizer import LLaDARecTokenizer, validate_sids
    from reproduced.llada_rec.trainer import Trainer
    from reproduced.llada_rec.utils import config_for_log, init_seed
    from sidrec.experiments.local import checksum, save_selected_metrics, write_json

    trackers = []
    if config["clearml_project"]:
        from clearml import Task

        # Accelerator's tracker must not replace the experiment RNG with seed 1337.
        Task.set_random_seed(None)
        trackers.append(
            ClearMLTracker(
                project_name=config["clearml_project"],
                task_name=f"{config['run_id']}_{args.stage}",
                auto_connect_frameworks=False,
                auto_connect_arg_parser=False,
            )
        )
    accelerator = Accelerator(
        cpu=args.cpu,
        mixed_precision=config["mixed_precision"],
        log_with=trackers or None,
        dataloader_config=DataLoaderConfiguration(split_batches=False),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    if args.stage == "build-sids" and accelerator.num_processes != 1:
        raise ValueError(
            "Build the native VQ tokenizer in one process; model training supports DDP"
        )
    validate_cache(args.cache_dir, config["category"])
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Use an empty output directory to avoid overwriting a previous run")
    accelerator.wait_for_everyone()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config.update(
        cache_dir=str(args.cache_dir),
        result_dir=str(args.output_dir),
        base_result_dir=str(args.output_dir),
        ckpt_dir="checkpoints",
        tensorboard_log_dir=str(args.output_dir / "tensorboard"),
        run_time="tokenizer" if args.stage == "build-sids" else "model",
        run_local_time=config["run_id"],
        sem_ids_dir="sem_ids",
        sem_ids_path=str(args.sids) if args.sids else None,
        embeddings=str(args.embeddings) if args.embeddings else None,
        embedding_item_ids=str(args.item_ids) if args.item_ids else None,
        checkpoint=str(args.checkpoint) if args.checkpoint else None,
        source_commit=json.loads((baseline.parent / "sources.json").read_text())["llada_rec"][
            "commit"
        ],
        stage=args.stage,
    )
    if accelerator.is_main_process:
        (args.output_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(config, sort_keys=True)
        )
        versions = {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "transformers",
                "accelerate",
                "datasets",
                "sentence-transformers",
                "numpy",
            )
        }
        versions["python"] = sys.version
        versions["processes"] = accelerator.num_processes
        versions["batch_size_scope"] = "per_process"
        versions["global_train_batch_size"] = config["train_batch_size"] * accelerator.num_processes
        (args.output_dir / "environment.json").write_text(json.dumps(versions, indent=2) + "\n")
    logging.basicConfig(level=logging.INFO)
    config.update(
        accelerator=accelerator, device=accelerator.device, use_ddp=accelerator.num_processes > 1
    )
    init_seed(config["rand_seed"], config["reproducibility"])
    with accelerator.main_process_first():
        dataset = AmazonReviews2023(config)
        splits = dataset.split()

    try:
        if args.stage == "build-sids":
            write_json(
                args.output_dir / "inputs.json",
                {
                    "embeddings_sha256": checksum(args.embeddings),
                    "item_ids_sha256": checksum(args.item_ids),
                    "processed_sha256": checksum(
                        args.cache_dir / "AmazonReviews2023" / config["category"] / "processed"
                    ),
                },
            )
            accelerator.init_trackers(config["run_id"], config=config_for_log(config))
            EmbeddingTokenizer(config, dataset)
            sid_path = args.output_dir / "sem_ids/tokenizer.sem_ids"
            validate_sids(sid_path, dataset.item2id, config)
            sids = json.loads(sid_path.read_text())
            collision_rate = 1 - len({tuple(codes) for codes in sids.values()}) / len(sids)
            metrics = {"sid_collision_rate": collision_rate}
        else:
            validate_sids(args.sids, dataset.item2id, config)
            identity = checkpoint_identity(config, dataset, args.sids)
            if args.checkpoint:
                saved = json.loads(args.checkpoint.with_suffix(".json").read_text())
                if saved != identity:
                    raise ValueError(
                        "Checkpoint does not match the model configuration, SID artifact or item mapping"
                    )
                splits = {"test": splits["test"]}
            tokenizer = LLaDARecTokenizer(config, dataset)
            tokenized = tokenizer.tokenize(splits)
            if any(len(rows) == 0 for rows in tokenized.values()):
                raise ValueError(
                    "Every requested split must contain at least one tokenized example"
                )
            loaders = {
                split: DataLoader(
                    rows,
                    shuffle=split == "train",
                    batch_size=config[
                        {
                            "train": "train_batch_size",
                            "val": "eval_batch_size",
                            "test": "test_batch_size",
                        }[split]
                    ],
                    collate_fn=tokenizer.collate_fn[split],
                )
                for split, rows in tokenized.items()
            }
            model = create_model(config, dataset, tokenizer).to(accelerator.device)
            trainer = Trainer(config, model, tokenizer)
            best_epoch = None
            if args.stage == "train":
                best_epoch, _ = trainer.fit(loaders["train"], loaders["val"])
                checkpoint = Path(trainer.saved_model_ckpt)
                if accelerator.is_main_process:
                    checkpoint.with_suffix(".json").write_text(
                        json.dumps(identity, indent=2) + "\n"
                    )
            else:
                accelerator.init_trackers(config["run_id"], config=config_for_log(config))
                trainer.model = accelerator.prepare(model)
                checkpoint = args.checkpoint
            accelerator.wait_for_everyone()
            accelerator.unwrap_model(trainer.model).load_state_dict(
                torch.load(checkpoint, map_location="cpu", weights_only=True),
            )
            metrics = trainer.evaluate(accelerator.prepare(loaders["test"]), split="test")
            if args.stage == "train":
                validation = trainer.evaluate(accelerator.prepare(loaders["val"]), split="val")
                if accelerator.is_main_process:
                    save_selected_metrics(
                        args.output_dir,
                        checkpoint,
                        validation,
                        metrics,
                        {"metric": config["val_metric"], "epoch": int(best_epoch)},
                    )
                    if (
                        config.get("clearml_upload_selected_checkpoint")
                        and config["clearml_project"]
                    ):
                        task = accelerator.get_tracker("clearml", unwrap=True)
                        export_checkpoint(task, args.output_dir, checkpoint)
        accelerator.log({f"test_{key}": value for key, value in metrics.items()})
        if accelerator.is_main_process:
            (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    finally:
        accelerator.end_training()


if __name__ == "__main__":
    main()
