"""Stage official Amazon CSVs and encode native item texts with a mounted encoder."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from accelerate import Accelerator
from sentence_transformers import SentenceTransformer

from sidrec.experiments.cli import add_reporting_arguments
from sidrec.experiments.huggingface import model_spec
from sidrec.experiments.local import checksum, finish_task, start_task, write_json

from .data import AmazonReviews2023, validate_cache
from .run import load_config
from .utils import init_seed


def main() -> None:
    """Preserve author preprocessing/text order; leave PCA and VQ to build-sids."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    add_reporting_arguments(parser)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    for path in (args.cache_dir, args.output_dir):
        if path.resolve().is_relative_to(root):
            parser.error("Cache and outputs must stay outside the checkout")
        if path.exists() and any(path.iterdir()):
            parser.error(f"Use a fresh directory: {path}")
    config = load_config(args.config)
    if args.no_clearml:
        config["clearml_project"] = None
    manifest = json.loads((args.raw_dir / "manifest.json").read_text())
    expected = json.loads((root / "configs/datasets/llada_rec_scientific.json").read_text())
    if manifest != expected or manifest["category"] != config["category"]:
        raise ValueError("Inputs do not match the pinned Scientific dataset manifest")
    accelerator = Accelerator()
    if accelerator.num_processes != 1 or accelerator.device.type != "cuda":
        raise ValueError("Prepare inputs in one CUDA process")
    args.output_dir.mkdir(parents=True)
    raw = args.cache_dir / "AmazonReviews2023" / config["category"] / "raw"
    raw.mkdir(parents=True)
    for name, record in manifest["files"].items():
        source = args.raw_dir / name
        if source.stat().st_size != record["size_bytes"] or checksum(source) != record["sha256"]:
            raise ValueError(f"Official archive checksum differs: {name}")
        with gzip.open(source, "rb") as src, (raw / name.removesuffix(".gz")).open("wb") as dst:
            shutil.copyfileobj(src, dst)
    validate_cache(args.cache_dir, config["category"])
    config.update(cache_dir=str(args.cache_dir), device=accelerator.device, accelerator=accelerator)
    init_seed(config["rand_seed"], config["reproducibility"])
    logging.basicConfig(level=logging.INFO)
    serializable = {
        key: value for key, value in config.items() if key not in ("device", "accelerator")
    }
    (args.output_dir / "resolved_config.yaml").write_text(yaml.safe_dump(serializable))
    write_json(args.output_dir / "inputs.json", manifest)
    task = start_task(
        serializable, args.output_dir, config["run_id"] + "_embeddings", config["clearml_project"]
    )
    failed = True
    try:
        dataset = AmazonReviews2023(config)
        splits = dataset.split()
        stats = manifest["verified_statistics"]
        training_examples = sum(max(len(seq) - 1, 0) for seq in splits["train"]["item_seq"])
        if (dataset.n_users - 1, dataset.n_items - 1, training_examples) != (
            stats["users"],
            stats["items"],
            stats["training_examples"],
        ):
            raise ValueError("Native preprocessing differs from verified Scientific statistics")
        item_ids = dataset.id_mapping["id2item"][1:]
        texts = [dataset.item2meta[item] for item in item_ids]
        encoder = SentenceTransformer(str(args.encoder), device="cuda", local_files_only=True)
        vectors = encoder.encode(
            texts,
            convert_to_numpy=True,
            batch_size=config["sent_emb_batch_size"],
            show_progress_bar=True,
            device="cuda",
        )
        if (
            vectors.shape != (len(item_ids), config["sent_emb_dim"])
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Unexpected or non-finite Sentence-T5 embeddings")
        np.save(
            args.output_dir / "item_embeddings.npy", vectors.astype(np.float32), allow_pickle=False
        )
        np.save(
            args.output_dir / "item_ids.npy", np.asarray(item_ids, dtype=str), allow_pickle=False
        )
        processed = raw.parent / "processed"
        for name in ("id_mapping.json", "all_item_seqs.json", "metadata.sentence.json"):
            shutil.copyfile(processed / name, args.output_dir / name)
        write_json(
            args.output_dir / "embeddings.json",
            {
                "encoder": model_spec(config["sent_emb_model"]),
                "encoder_sha256": checksum(args.encoder),
                "text_fields": ["title", "features", "categories", "description"],
                "text_processing": "Native AmazonReviews2023._clean_metadata, in item mapping order",
                "max_length": encoder.max_seq_length,
                "dimension": vectors.shape[1],
                "normalization": "Unchanged SentenceTransformer modules; no added normalization",
                "files": {
                    path.name: checksum(path)
                    for path in args.output_dir.iterdir()
                    if path.name
                    in (
                        "item_embeddings.npy",
                        "item_ids.npy",
                        "id_mapping.json",
                        "all_item_seqs.json",
                        "metadata.sentence.json",
                    )
                },
                "pca": "Not applied here; native build-sids fits whitened PCA to 128 dimensions",
            },
        )
        write_json(
            args.output_dir / "metrics.json",
            {
                "items": len(item_ids),
                "users": dataset.n_users - 1,
                "training_examples": training_examples,
            },
        )
        write_json(
            args.output_dir / "environment.json",
            {"torch": str(torch.__version__), "cuda": torch.version.cuda},
        )
        failed = False
    finally:
        finish_task(task, args.output_dir, failed=failed)


if __name__ == "__main__":
    main()
