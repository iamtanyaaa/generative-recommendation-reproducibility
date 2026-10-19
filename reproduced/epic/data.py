"""Explicit native leave-one-out preparation and saved-SID inputs for EPIC."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset


def digest(path: Path) -> str:
    """SHA256 of an external artifact, streamed from disk."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(source: Path, output: Path, dataset: dict, max_history: int) -> dict:
    """Prepare once from Amazon-2014 reviews or Amazon-2023 category CSVs.

    Preserve native source order on timestamp ties. Do not refilter supplied
    five-core data, deduplicate interactions, or reconstruct semantic IDs.
    """
    sequences: dict[str, list[str]] = {}
    item_order: dict[str, None] = {}
    files = []
    if dataset["format"] == "amazon2014":
        interactions = defaultdict(list)
        opener = gzip.open if source.suffix == ".gz" else open
        with opener(source, "rt", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    interactions[str(row["reviewerID"])].append(
                        (int(row["unixReviewTime"]), str(row["asin"]))
                    )
        for user, events in interactions.items():
            sequences[user] = [item for _, item in sorted(events, key=lambda event: event[0])]
            item_order.update(dict.fromkeys(sequences[user]))
        files.append(source)
    elif dataset["format"] == "amazon2023":
        for split in ("train", "valid", "test"):
            path = source / f"{dataset['category']}.{split}.csv"
            files.append(path)
            with path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    if not row["history"]:
                        continue
                    user, target = str(row["user_id"]), str(row["parent_asin"])
                    history = row["history"].split()
                    item_order.setdefault(target, None)
                    item_order.update(dict.fromkeys(history))
                    sequence = history + [target]
                    if len(sequence) > len(sequences.get(user, [])):
                        sequences[user] = sequence
    else:
        raise ValueError("Unknown native dataset format")
    if max_history < 1 or not sequences or any(len(seq) < 4 for seq in sequences.values()):
        raise ValueError("Need nonempty histories and at least four interactions per user")
    stats = dict(
        users=len(sequences), items=len(item_order), interactions=sum(map(len, sequences.values()))
    )
    if dataset.get("require_paper_counts", True) and stats != dataset["expected_stats"]:
        raise ValueError(
            f"Dataset statistics {stats} differ from expected {dataset['expected_stats']}"
        )
    if output.exists() and any(output.iterdir()):
        raise ValueError("Preparation requires an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "catalog.json").write_text(json.dumps({"item_ids": list(item_order)}) + "\n")
    counts = dict(train=0, validation=0, test=0)
    with ExitStack() as stack:
        handles = {
            split: stack.enter_context((output / f"{split}.jsonl").open("w")) for split in counts
        }
        for user, sequence in sequences.items():
            for split, positions in (
                ("train", range(1, len(sequence) - 2)),
                ("validation", [len(sequence) - 2]),
                ("test", [len(sequence) - 1]),
            ):
                for position in positions:
                    record = dict(
                        user_id=user,
                        history_item_ids=sequence[max(0, position - max_history) : position],
                        target_item_id=sequence[position],
                    )
                    handles[split].write(json.dumps(record) + "\n")
                    counts[split] += 1
    manifest = dict(
        profile="epic_native_leave_one_out_v1",
        dataset=dataset,
        max_history=max_history,
        stats=stats,
        examples=counts,
        sources={path.name: digest(path) for path in files},
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_catalog(
    data_dir: Path,
    sids: Path,
    positions: int,
    codebook_size: int,
    expected_sha256: str | None = None,
) -> tuple[list[str], Tensor]:
    """Align saved raw codes to prepared item IDs; preserve complete SID collisions."""
    if expected_sha256 and digest(sids) != expected_sha256:
        raise ValueError("SID artifact does not match the configured author checksum")
    item_ids = json.loads((data_dir / "catalog.json").read_text())["item_ids"]
    if (
        not item_ids
        or any(not isinstance(item, str) for item in item_ids)
        or len(set(item_ids)) != len(item_ids)
    ):
        raise ValueError("Catalog must contain distinct string item IDs")
    mapping = json.loads(sids.read_text())
    if not isinstance(mapping, dict) or set(mapping) != set(item_ids):
        raise ValueError("SID artifact and prepared catalog have different item IDs")
    for item, codes in mapping.items():
        if not isinstance(codes, list) or len(codes) != positions:
            raise ValueError(f"Invalid SID shape for {item}")
        if any(type(code) is not int or not 0 <= code < codebook_size for code in codes):
            raise ValueError(f"Invalid SID code for {item}")
    return item_ids, torch.tensor([mapping[item] for item in item_ids], dtype=torch.long)


class Examples(Dataset):
    """Consume explicit prepared examples, without changing their split or targets."""

    def __init__(self, path: Path, item_ids: list[str], max_history: int):
        self.max_history = max_history
        index = {item: row + 1 for row, item in enumerate(item_ids)}
        self.rows: list[tuple[list[int], int]] = []
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                history = [index[item] for item in row["history_item_ids"][-max_history:]]
                if not history:
                    raise ValueError("Empty recommendation history")
                self.rows.append((history, index[row["target_item_id"]]))
        if not self.rows:
            raise ValueError(f"Empty split: {path.name}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        history, target = self.rows[index]
        return {
            "input_ids": torch.tensor([0] * (self.max_history - len(history)) + history),
            "labels": torch.tensor([target]),
        }
