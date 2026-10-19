"""Prepare native data, pretrain LLaDA, train EPIC, or evaluate a selected checkpoint."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import math
import os
import platform
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from reproduced.epic.data import Examples, digest, load_catalog, prepare
from reproduced.epic.decoding import generate
from reproduced.epic.evaluator import evaluate
from reproduced.epic.model import (
    AuthorBackbone,
    AuthorEPIC,
    AuthorRecipe,
    EPICConfig,
    create_backbone,
    generate_author,
)
from reproduced.epic.retrieval import ItemCatalog
from reproduced.epic.trainer import train
from sidrec.experiments.cli import add_reporting_arguments
from sidrec.experiments.local import finish_task, save_selected_metrics, start_task
from sidrec.paths import PACKAGE_DIR

ROOT = Path(__file__).resolve().parents[2]
ARCHITECTURE_KEYS = (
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
    "dropout_rate",
    "init_fn",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "pretrain", "train", "evaluate"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="2014 reviews file or 2023 raw CSV directory")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--sids", type=Path)
    parser.add_argument("--backbone-checkpoint", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cpu", action="store_true")
    add_reporting_arguments(parser)
    parser.add_argument(
        "--allow-backbone-warm-start",
        action="store_true",
        help="Explicitly permit a non-author-trained compatible backbone",
    )
    args = parser.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.output_dir.is_relative_to(ROOT):
        parser.error("Data and output directories must be outside the source checkout")
    if args.allow_backbone_warm_start and args.stage != "train":
        parser.error("--allow-backbone-warm-start is only used by train")
    if args.stage == "prepare":
        required = ["source"]
        forbidden = ["data_dir", "sids", "checkpoint", "backbone_checkpoint"]
    else:
        required = ["data_dir", "sids"]
        forbidden = ["source"]
        required += {"train": ["backbone_checkpoint"], "evaluate": ["checkpoint"]}.get(
            args.stage, []
        )
        if args.stage != "train":
            forbidden.append("backbone_checkpoint")
        if args.stage != "evaluate":
            forbidden.append("checkpoint")
    for name in required:
        path = getattr(args, name)
        if path is None or not path.exists():
            parser.error(f"Missing input --{name.replace('_', '-')}")
    for name in forbidden:
        if getattr(args, name) is not None:
            parser.error(f"--{name.replace('_', '-')} is not used by {args.stage}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Use an empty output directory")
    return args


def load_checkpoint(
    path: Path, identity: dict, config: dict, device: torch.device, backbone_only: bool
) -> dict:
    """Reject incompatible SID/data/model identities before assigning any weights."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format") == "sidrec_epic_v1":
        if checkpoint["identity"] != identity:
            raise ValueError("Checkpoint data, SID mapping or backbone architecture mismatch")
        if backbone_only and checkpoint["kind"] != "backbone":
            raise ValueError("Adapter training requires a backbone checkpoint")
        if not backbone_only and (
            checkpoint["config"].get("profile") != config["profile"]
            or checkpoint["config"].get("author_recipe") != config["author_recipe"]
        ):
            raise ValueError("Checkpoint author recipe mismatch")
        if checkpoint["kind"] == "epic" and checkpoint["config"]["adapter"] != config["adapter"]:
            raise ValueError("Checkpoint adapter configuration mismatch")
        return checkpoint
    if not backbone_only:
        raise ValueError("Expected a sidrec_epic_v1 checkpoint")
    # Also accept our existing native LLaDA runner's plain state_dict + sidecar.
    metadata_path = path.with_suffix(".json")
    if not metadata_path.is_file():
        raise ValueError("A native LLaDA checkpoint requires its identity .json sidecar")
    metadata = json.loads(metadata_path.read_text())
    if metadata["sid_sha256"] != identity["sid_sha256"]:
        raise ValueError("Native backbone SID mapping mismatch")
    mapping = metadata["item2id"]
    mapping = {item: index for item, index in mapping.items() if index != 0}
    if mapping != identity["item2id"]:
        raise ValueError("Native backbone item mapping mismatch; use its original prepared catalog")
    expected = {
        **config["backbone"],
        "vq_n_codebooks": config["sid"]["num_positions"],
        "vq_codebook_size": config["sid"]["codebook_size"],
    }
    if any(expected.get(key) != value for key, value in metadata["model_config"].items()):
        raise ValueError("Native backbone architecture mismatch")
    return {"kind": "backbone", "model_state": checkpoint}


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    if config["profile"] != "epic_author_release_v1":
        raise ValueError("Unknown EPIC experiment profile")
    recipe = AuthorRecipe(**config.get("author_recipe", {}))
    config["author_recipe"] = asdict(recipe)
    # Expand adapter defaults into the recorded config and checkpoint identity.
    adapter = EPICConfig(**config["adapter"])
    config["adapter"] = asdict(adapter)
    if args.stage == "prepare":
        prepare(
            args.source, args.output_dir, config["dataset"], config["backbone"]["max_item_seq_len"]
        )
        return
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("This EPIC runner currently supports one process/device")
    device = torch.device("cpu" if args.cpu else "cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --cpu for a local test")
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    item_ids, codes = load_catalog(
        args.data_dir,
        args.sids,
        config["sid"]["num_positions"],
        config["sid"]["codebook_size"],
        config["sid"].get("sha256"),
    )
    manifest = json.loads((args.data_dir / "manifest.json").read_text())
    if manifest["profile"] != "epic_native_leave_one_out_v1":
        raise ValueError("Expected the explicitly named EPIC native preparation profile")
    if (
        manifest["dataset"] != config["dataset"]
        or manifest["max_history"] != config["backbone"]["max_item_seq_len"]
    ):
        raise ValueError("Prepared dataset profile does not match the experiment configuration")
    identity = dict(
        sid_sha256=digest(args.sids),
        item2id={item: row + 1 for row, item in enumerate(item_ids)},
        backbone={key: config["backbone"][key] for key in ARCHITECTURE_KEYS},
        sid=config["sid"],
        temperature=config["backbone"]["temperature"],
        data={
            name: digest(args.data_dir / name)
            for name in (
                "catalog.json",
                "manifest.json",
                "train.jsonl",
                "validation.jsonl",
                "test.jsonl",
            )
        },
    )
    backbone = create_backbone(
        config["backbone"], item_ids, codes, config["sid"]["codebook_size"], device
    )
    checkpoint = None
    if args.stage in {"train", "evaluate"}:
        checkpoint = load_checkpoint(
            args.backbone_checkpoint if args.stage == "train" else args.checkpoint,
            identity,
            config,
            device,
            backbone_only=args.stage == "train",
        )
    if args.stage == "train":
        source_config = checkpoint.get("config", {})
        exact_recipe = (
            source_config.get("profile") == "epic_author_release_v1"
            and source_config.get("author_recipe") == config["author_recipe"]
        )
        if not exact_recipe and not args.allow_backbone_warm_start:
            raise ValueError(
                "Compatible backbone was not trained with this author recipe; "
                "pretrain the author profile or explicitly pass "
                "--allow-backbone-warm-start for a named warm-start experiment"
            )
        if not exact_recipe:
            config["name"] += "_non_author_backbone_warm_start"
        config["backbone_initialization"] = {
            "author_recipe_match": exact_recipe,
            "source_profile": source_config.get("profile"),
            "explicit_warm_start": args.allow_backbone_warm_start,
        }
    if args.stage == "train":
        backbone.load_state_dict(checkpoint["model_state"], strict=True)
    kind = (
        checkpoint["kind"]
        if args.stage == "evaluate"
        else ("epic" if args.stage == "train" else "backbone")
    )
    model = (
        AuthorEPIC(backbone, adapter, config["sid"]["codebook_size"], recipe)
        if kind == "epic"
        else AuthorBackbone(backbone, recipe)
    ).to(device)
    catalog = (
        model.resolution_catalog
        if kind == "epic"
        else ItemCatalog(backbone.item_id2tokens[1:], config["sid"]["codebook_size"])
    )
    if args.stage == "evaluate":
        (backbone if kind == "backbone" else model).load_state_dict(
            checkpoint["model_state"], strict=True
        )
    topk = config["evaluation"]["topk"]
    if not topk or min(topk) < 1 or max(topk) > config["backbone"]["num_beams"]:
        raise ValueError("Evaluation topk must be positive and no greater than beam width")
    if config["backbone"]["val_num_beams"] < 5:
        raise ValueError("Validation NDCG@5 requires at least five beams")
    if config["backbone"]["gen_steps"] != config["sid"]["num_positions"]:
        raise ValueError("The native profile resolves one SID position per pass")
    training = dict(config["adapter_training" if kind == "epic" else "backbone_training"])
    splits = ["validation", "test"] if args.stage == "evaluate" else ["train", "validation", "test"]
    loaders = {
        split: DataLoader(
            Examples(
                args.data_dir / f"{split}.jsonl", item_ids, config["backbone"]["max_item_seq_len"]
            ),
            batch_size=training["batch_size"]
            if split == "train"
            else (
                config["evaluation"].get(
                    "validation_batch_size", config["evaluation"]["batch_size"]
                )
                if split == "validation"
                else config["evaluation"]["batch_size"]
            ),
            shuffle=split == "train",
            num_workers=config["num_workers"],
        )
        for split in splits
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (args.output_dir / "inputs.json").write_text(
        json.dumps(
            {
                **identity,
                "checkpoint_sha256": digest(args.checkpoint or args.backbone_checkpoint)
                if checkpoint
                else None,
            },
            indent=2,
        )
        + "\n"
    )
    versions = {
        name: importlib.metadata.version(name) for name in ("torch", "transformers", "numpy")
    }
    (args.output_dir / "environment.json").write_text(
        json.dumps({"python": platform.python_version(), **versions}, indent=2) + "\n"
    )
    sources = {
        str(path.relative_to(ROOT)): digest(path)
        for folder in (ROOT / "reproduced/epic", ROOT / "reproduced/llada_rec")
        for path in sorted(folder.rglob("*.py"))
    }
    sources["src/sidrec/evaluation/metrics.py"] = digest(PACKAGE_DIR / "evaluation/metrics.py")
    (args.output_dir / "source_hashes.json").write_text(json.dumps(sources, indent=2) + "\n")
    logging.basicConfig(level=logging.INFO)
    task = start_task(
        config,
        args.output_dir,
        f"{config['name']}_{args.stage}",
        None if args.no_clearml else config.get("clearml_project"),
    )
    failed = False

    def report(step: int, values: dict[str, float]) -> None:
        with (args.output_dir / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps({"step": step, **values}) + "\n")
        if task:
            for key, value in values.items():
                title, _, series = key.partition("/")
                task.get_logger().report_scalar(title, series or key, value=value, iteration=step)

    prediction_index = 0

    def predict(batch: dict, validation: bool = False, save_predictions: bool = True):
        nonlocal prediction_index
        decoder = generate_author if kind == "epic" else generate
        decoding_options = {"recipe": recipe, "adapter": model} if kind == "epic" else {}
        result = decoder(
            backbone,
            catalog,
            batch["input_ids"],
            5 if validation else max(topk),
            config["backbone"]["val_num_beams" if validation else "num_beams"],
            **decoding_options,
            measure_time=not validation and config["evaluation"]["measure_time"],
        )
        if not validation and save_predictions and config["evaluation"]["save_predictions"]:
            with (args.output_dir / "predictions.jsonl").open("a") as stream:
                for target, items, scores, sids in zip(
                    batch["labels"].reshape(-1).tolist(),
                    result.item_ids.tolist(),
                    result.scores.tolist(),
                    result.sids.tolist(),
                ):
                    record = dict(
                        index=prediction_index,
                        target_item_id=item_ids[target - 1],
                        item_ids=[item_ids[item - 1] if item > 0 else None for item in items],
                        scores=[score if math.isfinite(score) else None for score in scores],
                        sid_tokens=sids,
                    )
                    stream.write(json.dumps(record) + "\n")
                    prediction_index += 1
        return result

    best_path = args.output_dir / "best.pt"

    def save_best(step: int, metrics: dict) -> None:
        torch.save(
            dict(
                format="sidrec_epic_v1",
                kind=kind,
                identity=identity,
                config=config,
                model_state=(backbone if kind == "backbone" else model).state_dict(),
                step=step,
                validation=metrics,
            ),
            best_path,
        )

    try:
        if args.stage != "evaluate":
            summary = train(
                model,
                loaders["train"],
                training,
                device,
                validate=lambda: evaluate(
                    loaders["validation"], lambda batch: predict(batch, True), [5], device
                ),
                save_best=save_best,
                report=report,
            )
            (args.output_dir / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
            selected = torch.load(best_path, map_location=device, weights_only=True)
            (backbone if kind == "backbone" else model).load_state_dict(
                selected["model_state"], strict=True
            )
            checkpoint = selected
        model.eval()
        # Keep the native five-beam checkpoint selection; report every configured
        # metric on the selected weights with the same decoding as final test.
        validation_metrics = evaluate(
            loaders["validation"],
            lambda batch: predict(batch, save_predictions=False),
            topk,
            device,
        )
        metrics = evaluate(loaders["test"], predict, topk, device)
        (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        save_selected_metrics(
            args.output_dir,
            best_path if args.stage != "evaluate" else args.checkpoint,
            validation_metrics,
            metrics,
            {
                "metric": "ndcg@5",
                "step": checkpoint["step"],
                "kind": kind,
                "selection_validation": checkpoint.get("validation", {}),
                "selection_beams": config["backbone"]["val_num_beams"],
                "reporting_beams": config["backbone"]["num_beams"],
            },
        )
        report(0, {f"test/{key}": value for key, value in metrics.items()})
        logging.info("Selected-checkpoint test metrics: %s", metrics)
    except BaseException:
        failed = True
        raise
    finally:
        finish_task(task, args.output_dir, failed=failed, upload_checkpoint=not failed)


if __name__ == "__main__":
    main()
