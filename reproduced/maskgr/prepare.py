"""Convert author's P5 TFRecords and GRID SID tensor without re-splitting data."""

import argparse
import hashlib
import json
from collections.abc import Iterable, Iterator
from itertools import chain
from pathlib import Path

import numpy as np
import torch
import yaml


def checksum(path: Path) -> str:
    """Hash an artifact without loading it into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_records(paths: list[Path]) -> Iterator[dict]:
    """Read native GZIP TFRecords; TensorFlow is needed only for this conversion."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "Run conversion in a preparation environment with TensorFlow; "
            "MaskGR training itself does not require it"
        ) from exc
    for path in paths:
        for record in tf.data.TFRecordDataset(str(path), compression_type="GZIP"):
            features = tf.train.Example.FromString(record.numpy()).features.feature
            if (
                "sequence_data" not in features
                or features["sequence_data"].WhichOneof("kind") != "int64_list"
            ):
                raise ValueError(f"{path}: expected integer sequence_data in tf.train.Example")
            row = {"sequence_data": list(features["sequence_data"].int64_list.value)}
            if "user_id" in features:
                if features["user_id"].WhichOneof("kind") != "int64_list":
                    raise ValueError(f"{path}: expected integer user_id")
                row["user_id"] = list(features["user_id"].int64_list.value)
            yield row


def convert_sids(source: Path, destination: Path, positions: int, vocab_size: int) -> int:
    """Preserve native direct indexing, SID codes and catalog order."""
    codes = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(codes, torch.Tensor) or codes.ndim != 2 or codes.shape[0] != positions:
        raise ValueError(
            "Expected native GRID tensor [positions, items] matching configured positions"
        )
    codes = codes.t().contiguous()
    if codes.dtype not in (torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("GRID codes must be integers")
    if codes.shape[0] == 0 or torch.any(codes < 0) or torch.any(codes >= vocab_size):
        raise ValueError("GRID codes must be nonempty and in [0, vocab_size)")
    count = codes.shape[0]
    np.savez(destination, item_ids=np.arange(count).astype(str), sids=codes.long().numpy())
    return count


def read_training_shards(paths: list[Path], lengths: list[int]) -> Iterator[dict]:
    """Record original file boundaries while preserving the input row stream."""
    for path in paths:
        count = 0
        for row in read_records([path]):
            count += 1
            yield row
        lengths.append(count)


def write_sequences(
    records: Iterable[dict], destination: Path, num_items: int, evaluate: bool
) -> int:
    """Keep rows, duplicates and full sequence order; last item becomes the target field."""
    count = 0
    with destination.open("x") as stream:
        for row in records:
            sequence = row["sequence_data"]
            if not sequence or any(
                type(item) is not int or not 0 <= item < num_items for item in sequence
            ):
                raise ValueError("Each native sequence must contain valid direct SID-table indices")
            if evaluate and len(sequence) < 2:
                raise ValueError("Native evaluation requires a history item and a target")
            ids = [str(item) for item in sequence]
            example = {"history_item_ids": ids[:-1], "target_item_id": ids[-1]}
            if "user_id" in row:
                example["user_id"] = row["user_id"]
            stream.write(json.dumps(example) + "\n")
            count += 1
    if count == 0:
        raise ValueError(f"Empty split: {destination.name}")
    return count


def main() -> None:
    """Require explicit split files; never infer a new split or construct replacement SIDs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--sids", type=Path, required=True, help="Native GRID .pt tensor [positions, items]"
    )
    for split in ("train", "validation", "test"):
        parser.add_argument(f"--{split}-files", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Prepared data must stay outside the repository")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Use an empty or new output directory")
    splits = {
        split: [p.resolve() for p in getattr(args, f"{split}_files")]
        for split in ("train", "validation", "test")
    }
    inputs = [
        args.config.resolve(),
        args.sids.resolve(),
        *(p for paths in splits.values() for p in paths),
    ]
    if any(not p.is_file() for p in inputs):
        parser.error("Every input must be an existing local file")
    if len(set(inputs)) != len(inputs):
        parser.error("Input paths must be distinct, including across splits")
    config = yaml.safe_load(args.config.read_text())
    settings = config["model"]
    # Resolve the optional dependency before creating any output.
    readers = {split: read_records(paths) for split, paths in splits.items()}
    shard_lengths: list[int] = []
    readers["train"] = read_training_shards(splits["train"], shard_lengths)
    first = {split: next(reader, None) for split, reader in readers.items()}
    if any(row is None for row in first.values()):
        parser.error("All three splits must be nonempty")

    output.mkdir(parents=True, exist_ok=True)
    num_items = convert_sids(
        args.sids, output / "sids.npz", settings["num_positions"], settings["vocab_size"]
    )
    counts = {
        split: write_sequences(
            chain([first[split]], readers[split]),
            output / f"{split}.jsonl",
            num_items,
            evaluate=split != "train",
        )
        for split in splits
    }
    (output / "train_shards.json").write_text(
        json.dumps(
            {
                "shard_lengths": shard_lengths,
                "train_sha256": checksum(output / "train.jsonl"),
                "source_files": [str(path) for path in splits["train"]],
            },
            indent=2,
        )
        + "\n"
    )
    source = json.loads((Path(__file__).resolve().parents[1] / "sources.json").read_text())[
        "maskgr"
    ]
    manifest = {
        "profile": config["reproduction_profile"],
        "upstream_commit": source["commit"],
        "conversion": "native_p5_grid_v1",
        "item_ids": "Unchanged native SID-table indices as strings",
        "num_items": num_items,
        "num_positions": settings["num_positions"],
        "counts": counts,
        "split_files": {split: [str(p) for p in paths] for split, paths in splits.items()},
        "inputs": {str(p): checksum(p) for p in inputs},
        "outputs": {p.name: checksum(p) for p in sorted(output.iterdir()) if p.is_file()},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
