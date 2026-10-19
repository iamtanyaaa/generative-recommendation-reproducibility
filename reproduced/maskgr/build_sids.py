"""Build GRID item embeddings, then residual k-means SIDs for MaskGR."""

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

from sidrec.experiments.cli import add_reporting_arguments


def main() -> None:
    """Keep model downloads, data delivery and artifact export outside the computation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("embeddings", "sids", "all"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--item-files", type=Path, nargs="+")
    parser.add_argument(
        "--encoder-dir", type=Path, help="Local Hugging Face T5 encoder/tokenizer snapshot"
    )
    parser.add_argument("--embeddings-dir", type=Path, help="Completed embeddings stage output")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    add_reporting_arguments(parser)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output_dir.resolve()
    if output.is_relative_to(root):
        parser.error("Outputs must stay outside the repository")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Use a new or empty output directory")
    if not args.config.is_file():
        parser.error("Missing configuration file")
    if args.stage in ("embeddings", "all"):
        if not args.item_files or any(not p.is_file() for p in args.item_files):
            parser.error("embeddings requires existing --item-files")
        if not args.encoder_dir or not args.encoder_dir.is_dir() or args.embeddings_dir:
            parser.error("embeddings requires --encoder-dir and does not accept --embeddings-dir")
    elif not args.embeddings_dir or args.item_files or args.encoder_dir:
        parser.error("sids requires --embeddings-dir, without item files or encoder")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This GRID launcher supports one process")
    if args.stage == "all":
        # Separate processes release the large T5 encoder before fitting GRID.
        command = [sys.executable, "-m", "reproduced.maskgr.build_sids"]
        shared = ["--config", str(args.config), "--device", args.device]
        if not args.no_clearml:
            shared.append("--clearml")
        subprocess.run(
            command
            + ["embeddings"]
            + shared
            + ["--encoder-dir", str(args.encoder_dir), "--output-dir", str(output / "embeddings")]
            + ["--item-files", *(str(path) for path in args.item_files)],
            check=True,
        )
        subprocess.run(
            command
            + ["sids"]
            + shared
            + [
                "--embeddings-dir",
                str(output / "embeddings"),
                "--output-dir",
                str(output / "sids"),
            ],
            check=True,
        )
        return
    import numpy as np
    import torch
    import yaml
    from accelerate.utils import set_seed

    from reproduced.maskgr.grid import assign_sids, encode_texts, fit_quantizer, read_items
    from reproduced.maskgr.prepare import checksum

    config = yaml.safe_load(args.config.read_text())
    if args.no_clearml:
        config["clearml_project"] = None
    encoder_settings, quantization = config["encoder"], config["quantization"]
    for key in (
        "num_codebooks",
        "codebook_size",
        "init_buffer_size",
        "batch_size",
        "inference_batch_size",
        "max_steps",
        "max_epochs",
    ):
        if type(quantization[key]) is not int or quantization[key] < 1:
            raise ValueError(f"quantization.{key} must be a positive integer")
    if quantization["max_steps"] < quantization["num_codebooks"]:
        raise ValueError("max_steps must allow at least one update per codebook")
    if quantization["init_buffer_size"] < quantization["codebook_size"]:
        raise ValueError("init_buffer_size must be at least codebook_size")
    if quantization["precision"] not in ("float32", "bf16-mixed"):
        raise ValueError("Supported precision: float32 or bf16-mixed")
    if (
        quantization["learning_rate"] <= 0
        or quantization["codebook_size"] > config["maskgr_vocab_size"]
    ):
        raise ValueError(
            "Learning rate must be positive and codebooks must fit the MaskGR vocabulary"
        )
    if (
        min(
            encoder_settings["max_length"],
            encoder_settings["batch_size"],
            encoder_settings["embedding_dim"],
        )
        < 1
    ):
        raise ValueError("Encoder dimensions and batch size must be positive")
    set_seed(config["seed"])
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    source = json.loads((Path(__file__).resolve().parents[1] / "sources.json").read_text())[
        "maskgr_grid"
    ]
    inputs = {str(args.config.resolve()): checksum(args.config)}
    encoder_identity = None
    if args.stage == "embeddings":
        item_ids, texts = read_items(args.item_files)
        inputs.update({str(p.resolve()): checksum(p) for p in args.item_files})
        from transformers import AutoTokenizer, T5EncoderModel

        # Hash the supplied snapshot; do not choose a moving Hub revision implicitly.
        model_files = {
            str(p.relative_to(args.encoder_dir)): checksum(p)
            for p in sorted(args.encoder_dir.rglob("*"))
            if p.is_file() and ".git" not in p.parts
        }
        encoder_identity = {
            "name": encoder_settings["name"],
            "snapshot_files": model_files,
            "pooling": "mean_nonpadding_including_eos",
            "normalize": False,
            "text": "native prejoined text, unchanged",
            "max_length": encoder_settings["max_length"],
            "dtype": "float32",
            "padding": "max_length",
            "truncation": True,
            "add_special_tokens": True,
        }
        tokenizer = AutoTokenizer.from_pretrained(args.encoder_dir, local_files_only=True)
        encoder = T5EncoderModel.from_pretrained(
            args.encoder_dir, local_files_only=True, dtype=torch.float32
        )
        if encoder.config.d_model != encoder_settings["embedding_dim"]:
            raise ValueError("Encoder hidden dimension does not match configuration")
    else:
        folder = args.embeddings_dir
        metadata = json.loads((folder / "metadata.json").read_text())
        if metadata["stage"] != "embeddings" or metadata["grid_commit"] != source["commit"]:
            raise ValueError("Expected a completed embeddings artifact from this GRID adaptation")
        for name in ("item_embeddings.npy", "item_ids.npy"):
            path = folder / name
            digest = checksum(path)
            if digest != metadata["outputs"][name]:
                raise ValueError(f"Embedding artifact checksum mismatch: {name}")
            inputs[str(path.resolve())] = digest
        inputs[str((folder / "metadata.json").resolve())] = checksum(folder / "metadata.json")
        item_ids = np.load(folder / "item_ids.npy", allow_pickle=False)
        array = np.load(folder / "item_embeddings.npy", allow_pickle=False)
        if (
            item_ids.ndim != 1
            or item_ids.dtype.kind not in "iu"
            or not np.array_equal(item_ids, np.arange(len(item_ids)))
        ):
            raise ValueError("Embedding rows must preserve native contiguous item IDs")
        if (
            array.shape != (len(item_ids), encoder_settings["embedding_dim"])
            or array.dtype != np.float32
        ):
            raise ValueError("Expected float32 embedding matrix with configured dimensions")
        if len(item_ids) == 0 or not np.isfinite(array).all():
            raise ValueError("Embeddings must be nonempty and finite")
        embeddings = torch.from_numpy(array)
        encoder_identity = metadata["encoder"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    task = None
    if config["clearml_project"]:
        from clearml import Task

        task = Task.init(
            project_name=config["clearml_project"],
            task_name=f"{config['run_name']}_{args.stage}",
            auto_connect_frameworks=False,
            auto_connect_arg_parser=False,
        )
        task.connect_configuration(
            {
                "config": config,
                "inputs": inputs,
                "grid_commit": source["commit"],
                "encoder": encoder_identity,
                "device": str(device),
            }
        )

    def report(values: dict, step: int) -> None:
        print(json.dumps({"step": step, **values}), flush=True)
        if task:
            for key, value in values.items():
                title, _, series = key.partition("/")
                task.get_logger().report_scalar(
                    title=title, series=series or title, value=value, iteration=step
                )

    try:
        if args.stage == "embeddings":
            embeddings = encode_texts(
                texts,
                tokenizer,
                encoder,
                encoder_settings["batch_size"],
                encoder_settings["max_length"],
                device,
            )
            if not torch.isfinite(embeddings).all():
                raise FloatingPointError("Non-finite item embeddings")
            np.save(output / "item_embeddings.npy", embeddings.numpy())
            np.save(output / "item_ids.npy", item_ids)
            stats = {"num_items": len(item_ids), "embedding_dim": embeddings.shape[1]}
        else:
            model = fit_quantizer(embeddings, quantization, device, report)
            sids, stats = assign_sids(
                model, embeddings, quantization["inference_batch_size"], config["maskgr_vocab_size"]
            )
            torch.save(sids, output / "sids.pt")  # Native [positions, items] for prepare.py.
            np.savez(output / "sids.npz", item_ids=item_ids.astype(str), sids=sids.t().numpy())
            torch.save(
                {
                    "centroids": torch.stack(
                        [layer.centroids.detach().cpu() for layer in model.quantization_layer_list]
                    ),
                    "quantization": quantization,
                    "grid_commit": source["commit"],
                    "inputs": inputs,
                },
                output / "codebooks.pt",
            )
        report(stats, 0)
        manifest = {
            "stage": args.stage,
            "profile": config["reproduction_profile"],
            "grid_commit": source["commit"],
            "inputs": inputs,
            "encoder": encoder_identity,
            "device": str(device),
            "stats": stats,
            "python": sys.version,
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "numpy")
            },
            "outputs": {p.name: checksum(p) for p in sorted(output.iterdir()) if p.is_file()},
        }
        (output / "metadata.json").write_text(json.dumps(manifest, indent=2) + "\n")
    finally:
        if task:
            task.close()


if __name__ == "__main__":
    main()
