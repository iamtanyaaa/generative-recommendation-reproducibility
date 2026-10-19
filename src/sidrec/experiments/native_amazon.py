"""Local orchestration shared by the RPG and DiffGRM native runners.

Their dataset, tokenizer, model, trainer and evaluator remain method-specific.
Inputs are local paths; this module stages a writable cache and records results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path

import torch
import yaml
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import DistributedDataParallelKwargs, GradientAccumulationPlugin, set_seed
from torch.utils.data import DataLoader

from sidrec.experiments.cli import add_reporting_arguments
from sidrec.paths import ROOT, shared_sources

from .huggingface import download_model, model_spec
from .local import checksum, finish_task, save_selected_metrics, start_task, write_json


def prepared_cache_checksum(directory: Path, category: str) -> str:
    """Verify flat prepared inputs against the original native cache identity."""
    native = directory / "AmazonReviews2014"
    if native.is_dir():
        return checksum(native)
    files = sorted(path for path in directory.iterdir() if path.name != "manifest.json")
    if not files or any(not path.is_file() for path in files):
        raise ValueError("Expected flat prepared files and manifest.json")
    digest = hashlib.sha256()
    for path in files:
        digest.update(f"{category}/processed/{path.name}".encode() + b"\0")
        digest.update(checksum(path).encode() + b"\0")
    return digest.hexdigest()


def checkpoint_identity(config: dict, manifest: dict) -> dict:
    """Bind weights to data/SIDs and research settings, allowing evaluation changes."""
    operational = {
        "cache_dir",
        "log_dir",
        "ckpt_dir",
        "tensorboard_log_dir",
        "checkpoint_path",
        "metrics_dir",
        "accelerator",
        "device",
        "use_ddp",
        "run_local_time",
        "run_id",
        "clearml_project",
        "num_proc",
        "num_workers",
        "faiss_omp_num_threads",
        "opq_use_gpu",
        "opq_gpu_id",
        "sent_emb_batch_size",
        "force_regenerate_opq",
        "allow_sid_fit",
        "eval_batch_size",
        "topk",
        "metrics",
        "val_metric",
        "num_beams",
        "n_edges",
        "propagation_steps",
        "chunk_size",
        "beam_search_modes",
        "vectorized_beam_search",
        "ablate_decode",
        "random_beam",
    }
    settings = {key: value for key, value in config.items() if key not in operational}
    settings["sent_emb_model"] = Path(settings["sent_emb_model"]).name
    return deepcopy(
        {
            "model": manifest["model"],
            "raw_sha256": manifest["raw_sha256"],
            "cache_sha256": manifest["cache_sha256"],
            "sid_settings": manifest["sid_settings"],
            "research_settings": settings,
        }
    )


def verify_checkpoint(checkpoint: Path, identity: dict) -> None:
    """Reject unbound weights, altered checkpoints and incompatible prepared inputs."""
    sidecar = checkpoint.with_suffix(".identity.json")
    if not sidecar.is_file():
        raise ValueError(f"Checkpoint requires its identity sidecar: {sidecar}")
    metadata = json.loads(sidecar.read_text())
    if (
        metadata.get("format") != "sidrec_native_checkpoint_v1"
        or metadata.get("identity") != identity
    ):
        raise ValueError("Checkpoint data, SID mapping or research configuration differs")
    if metadata.get("checkpoint_sha256") != checksum(checkpoint):
        raise ValueError("Checkpoint content differs from its identity sidecar")


def parse_args() -> argparse.Namespace:
    """Use separate preparation/training stages with explicit external directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--encoder-dir", type=Path)
    parser.add_argument("--prepared-cache", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    add_reporting_arguments(parser)
    args = parser.parse_args()
    required = () if args.stage == "prepare" else ("prepared_cache",)
    if args.encoder_dir is not None:
        required += ("encoder_dir",)
    if args.stage == "evaluate":
        required += ("checkpoint",)
    for name in ("config", "raw_dir", *required):
        path = getattr(args, name)
        if path is None or not path.exists():
            parser.error(f"Missing input --{name.replace('_', '-')}")
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.is_relative_to(ROOT):
        parser.error("Outputs and cache must stay outside the checkout")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    return args


def run(
    args: argparse.Namespace,
    config: dict,
    *,
    dataset_type: type,
    tokenizer_type: type,
    model_type: type,
    trainer_type: type,
    evaluation_callback=None,
) -> None:
    """Compose the native components, preserving their losses and ranking semantics."""
    output = args.output_dir
    accelerator = Accelerator(
        cpu=args.device == "cpu",
        log_with=["clearml"] if not args.no_clearml and config.get("clearml_project") else None,
        mixed_precision=config.get("mixed_precision", "no"),
        # Native trainers update every batch; accumulation must not come from the image env.
        gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=1),
        dataloader_config=DataLoaderConfiguration(split_batches=True),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    if evaluation_callback is not None and (
        args.stage != "evaluate" or accelerator.num_processes != 1
    ):
        raise ValueError("Custom inference evaluation requires single-process evaluate")
    if args.stage == "prepare" and accelerator.num_processes != 1:
        raise ValueError("Build the shared SID cache once, using one preparation process")
    encoder_spec = model_spec(config["sent_emb_model"])
    config["sent_emb_revision"] = encoder_spec["revision"]
    config.update(
        cache_dir=str(output / "cache"),
        log_dir=str(output / "logs"),
        ckpt_dir=str(output),
        tensorboard_log_dir=str(output / "tensorboard"),
        checkpoint_path=str(output / "best.pt"),
        metrics_dir=str(output),
    )
    if args.encoder_dir is not None:
        config["sent_emb_model"] = str(args.encoder_dir)
    if args.stage != "prepare":
        config["force_regenerate_opq"] = False
    config["allow_sid_fit"] = args.stage == "prepare"
    set_seed(config["rand_seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(config["reproducibility"])
    raw_files = {
        kind: args.raw_dir
        / f"{kind}_{config['category']}{'_5' if kind == 'reviews' else ''}.json.gz"
        for kind in ("reviews", "meta")
    }
    signatures = {name: checksum(path) for name, path in raw_files.items()}
    # These keys affect item representations, SID values or native preparation.
    sid_settings = {
        key: value
        for key, value in config.items()
        if key.startswith(("sent_emb_", "rq_kmeans_", "sid_"))
        or key
        in (
            "category",
            "metadata",
            "n_digit",
            "n_codebook",
            "codebook_size",
            "normalize_after_pca",
            "train_sliding",
            "min_hist_len",
            "rand_seed",
            "disable_opq",
        )
    }
    sid_settings["sent_emb_model"] = Path(config["sent_emb_model"]).name
    sid_settings["disable_opq"] = bool(config.get("disable_opq", False))
    if args.prepared_cache is not None:
        manifest = json.loads((args.prepared_cache / "manifest.json").read_text())
        if manifest["model"] != config["model"] or manifest["raw_sha256"] != signatures:
            raise ValueError("Prepared cache belongs to different data or a different model")
        if manifest["sid_settings"] != sid_settings:
            raise ValueError("Prepared SID configuration differs from this experiment")
        if (
            prepared_cache_checksum(args.prepared_cache, config["category"])
            != manifest["cache_sha256"]
        ):
            raise ValueError("Prepared cache content differs from its manifest")
        identity = checkpoint_identity(config, manifest)
        if args.stage == "evaluate":
            verify_checkpoint(args.checkpoint, identity)
    if accelerator.is_main_process:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Use a new, empty output directory")
        output.mkdir(parents=True, exist_ok=True)
        if args.prepared_cache:
            native = args.prepared_cache / "AmazonReviews2014"
            if native.is_dir():
                shutil.copytree(native, output / "cache/AmazonReviews2014")
            else:
                processed = output / "cache/AmazonReviews2014" / config["category"] / "processed"
                processed.mkdir(parents=True)
                for path in args.prepared_cache.iterdir():
                    if path.name != "manifest.json":
                        shutil.copyfile(path, processed / path.name)
        raw = output / "cache/AmazonReviews2014" / config["category"] / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        for path in raw_files.values():
            (raw / path.name).symlink_to(path.resolve())
        write_json(
            output / "inputs.json",
            {
                "raw_sha256": signatures,
                "prepared_cache_sha256": checksum(args.prepared_cache)
                if args.prepared_cache
                else None,
                "encoder_sha256": checksum(args.encoder_dir) if args.encoder_dir else None,
            },
        )
        (output / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        write_json(
            output / "environment.json",
            {
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "device": str(accelerator.device),
                "processes": accelerator.num_processes,
                "mixed_precision": accelerator.mixed_precision,
                "gradient_accumulation_steps": accelerator.gradient_accumulation_steps,
                "distributed_type": accelerator.distributed_type.value,
                "batch_size_scope": "global",
                "packages": {
                    name: version(name)
                    for name in (
                        "accelerate",
                        "datasets",
                        "faiss-cpu",
                        "numpy",
                        "scikit-learn",
                        "sentence-transformers",
                        "transformers",
                    )
                },
            },
        )
        root = ROOT
        source = Path(model_type.__module__.replace(".", "/")).parent
        write_json(
            output / "source_hashes.json",
            {
                str(path.relative_to(root)): checksum(path)
                for folder in (root / source,)
                for path in sorted(folder.rglob("*.py"))
            }
            | {name: checksum(path) for name, path in shared_sources().items()},
        )
    accelerator.wait_for_everyone()
    config.update(
        accelerator=accelerator, device=accelerator.device, use_ddp=accelerator.num_processes > 1
    )
    logging.basicConfig(level=logging.INFO)
    task = None
    failed = False
    try:
        if accelerator.is_main_process and not args.no_clearml:
            serializable = {
                key: value for key, value in config.items() if key not in ("accelerator", "device")
            }
            task = start_task(
                serializable,
                output,
                f"{config['run_id']}_{args.stage}",
                config.get("clearml_project"),
            )
        if args.stage == "prepare" and args.encoder_dir is None:
            # Authenticate reporting before spending time on a large model download.
            args.encoder_dir = download_model(**encoder_spec)
            config["sent_emb_model"] = str(args.encoder_dir)
            inputs = json.loads((output / "inputs.json").read_text())
            inputs["encoder_sha256"] = checksum(args.encoder_dir)
            write_json(output / "inputs.json", inputs)
            serializable = {
                key: value for key, value in config.items() if key not in ("accelerator", "device")
            }
            (output / "resolved_config.yaml").write_text(
                yaml.safe_dump(serializable, sort_keys=False)
            )
            if task is not None:
                task.connect(serializable, name="experiment")
                task.connect(inputs, name="inputs")
        with accelerator.main_process_first():
            dataset = dataset_type(config)
            # Native OPQ tokenizers fit codebooks only on training items.
            splits = dataset.split()
            tokenizer = tokenizer_type(config, dataset)
        if args.stage == "prepare":
            # Do not export raw-file symlinks into reusable processed inputs.
            for path in raw_files.values():
                (raw / path.name).unlink()
            raw.rmdir()
            write_json(
                output / "cache/manifest.json",
                {
                    "model": config["model"],
                    "raw_sha256": signatures,
                    "sid_settings": sid_settings,
                    "cache_sha256": checksum(output / "cache/AmazonReviews2014"),
                },
            )
            return
        if args.stage == "evaluate":
            splits = {key: value for key, value in splits.items() if key != "train"}
        tokenized = tokenizer.tokenize(splits)
        loaders = {
            split: DataLoader(
                rows,
                shuffle=split == "train",
                batch_size=config["train_batch_size"]
                if split == "train"
                else config["eval_batch_size"],
                collate_fn=tokenizer.collate_fn[split],
            )
            for split, rows in tokenized.items()
        }
        if torch.initial_seed() != config["rand_seed"]:
            raise RuntimeError("Training seed was changed before model initialization")
        logging.info("Model initialization seed: %s", torch.initial_seed())
        model = model_type(config, dataset, tokenizer)
        trainer = trainer_type(config, model, tokenizer)
        best_epoch = None
        if args.stage == "train":
            best_epoch, _ = trainer.fit(loaders["train"], loaders["val"])
        checkpoint = Path(trainer.saved_model_ckpt) if args.stage == "train" else args.checkpoint
        accelerator.wait_for_everyone()
        if args.stage == "train" and accelerator.is_main_process:
            write_json(
                checkpoint.with_suffix(".identity.json"),
                {
                    "format": "sidrec_native_checkpoint_v1",
                    "identity": identity,
                    "checkpoint_sha256": checksum(checkpoint),
                },
            )
        accelerator.wait_for_everyone()
        verify_checkpoint(checkpoint, identity)
        model = accelerator.unwrap_model(trainer.model)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        trainer.model = model.to(accelerator.device)
        if evaluation_callback is not None:
            evaluation_callback(model, tokenizer, loaders, splits, output, task)
            return
        validation = trainer.evaluate(accelerator.prepare_data_loader(loaders["val"]), split="val")
        if hasattr(model, "generate_w_decoding_graph"):
            model.generate_w_decoding_graph = True
        test = trainer.evaluate(accelerator.prepare_data_loader(loaders["test"]), split="test")
        if accelerator.is_main_process:
            write_json(output / "metrics.json", test)
            save_selected_metrics(
                output,
                checkpoint,
                validation,
                test,
                {"metric": config["val_metric"], "epoch": best_epoch},
            )
    except BaseException:
        failed = True
        raise
    finally:
        finish_task(
            task,
            output,
            failed=failed,
            upload_checkpoint=config.get("clearml_upload_selected_checkpoint", False),
        )
        accelerator.end_training()
