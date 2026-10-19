"""SETRec native splits and author dictionary imports.

These splits are separate from the shared temporal benchmark. NumPy dictionary
imports are for trusted author artifacts (their format uses pickle).
"""

from __future__ import annotations

import gzip
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np


def prepare(source: Path, settings: dict) -> dict:
    """Read supplied splits or apply the explicitly selected native raw profile."""
    if settings["format"] == "setrec_numpy":
        return import_splits(source)
    if settings["format"] == "amazon23_jsonl":
        return prepare_amazon(source, settings)
    raise ValueError("data.format must be setrec_numpy or amazon23_jsonl")


def preparation_inputs(source: Path, settings: dict) -> dict[str, Path]:
    """Only fingerprint files consumed by preparation, not adjacent model artifacts."""
    if settings["format"] == "setrec_numpy":
        names = ["training_dict.npy", "validation_dict.npy", "testing_dict.npy"]
        if (source / "item_map_reverse.npy").exists():
            names.append("item_map_reverse.npy")
        return {name: source / name for name in names}
    return {"source": source}


def read_jsonl(path: Path):
    """Read plain or gzip-compressed JSONL without changing record order."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def import_splits(directory: Path) -> dict:
    """Preserve supplied zero-based dictionaries, shifting model IDs by one."""
    splits = [
        np.load(directory / name, allow_pickle=True).item()
        for name in ("training_dict.npy", "validation_dict.npy", "testing_dict.npy")
    ]
    if any(not isinstance(split, dict) for split in splits):
        raise ValueError("Expected SETRec user-to-item-list dictionaries")
    users = list(splits[0])
    if not users or any(set(split) != set(users) for split in splits):
        raise ValueError("All three dictionaries must contain the same nonempty user set")
    items = [item for split in splits for row in split.values() for item in row]
    if not items or any(
        not isinstance(item, (int, np.integer)) or isinstance(item, bool) or item < 0
        for item in items
    ):
        raise ValueError("Source item IDs must be nonnegative integers")
    count = max(items) + 1
    mapping = directory / "item_map_reverse.npy"
    if mapping.exists():
        reverse = np.load(mapping, allow_pickle=True).item()
        if set(reverse) != set(range(len(reverse))) or len(reverse) < count:
            raise ValueError("item_map_reverse.npy must cover every catalog row")
        item_ids = [str(reverse[index]) for index in range(len(reverse))]
    else:
        if set(items) != set(range(count)):
            raise ValueError("Sparse source item IDs require item_map_reverse.npy")
        item_ids = [str(index) for index in range(count)]
    data = {
        "format": "sidrec_sid_repro_splits_v1",
        "origin": "imported_setrec_dictionaries",
        "item_ids": item_ids,
        "user_ids": [str(user) for user in users],
        **{
            name: [[int(item) + 1 for item in split[user]] for user in users]
            for name, split in zip(("train", "validation", "test"), splits)
        },
    }
    validate_splits(data)
    return data


def prepare_amazon(path: Path, settings: dict) -> dict:
    """SID-Repro Amazon-2023 deduplication, k-core, time thresholds and ID shuffle.

    Last user/item event wins. Timestamp ties retain source insertion order.
    Filtering precedes splitting, exactly as in the reference preparation.
    """
    k = settings["k_core"]
    ratio, multiplier = settings["split_ratio"], settings["val_multiplier"]
    if k < 0 or not 0 < ratio < 1 or multiplier <= 1 or ratio * multiplier >= 1:
        raise ValueError("Invalid native split parameters")
    interactions: dict[str, dict[str, int]] = {}
    for record in read_jsonl(path):
        user = record[settings["user_key"]]
        item = record.get(settings["item_key"]) or record[settings["item_fallback_key"]]
        timestamp = int(record[settings["time_key"]])
        if not user or not item:
            raise ValueError("Empty user or item ID")
        row = interactions.setdefault(str(user), {})
        row[str(item)] = max(timestamp, row.get(str(item), timestamp))
    while k:
        counts = Counter(item for row in interactions.values() for item in row)
        bad = {item for item, count in counts.items() if count < k}
        filtered = {
            user: {item: time for item, time in row.items() if item not in bad}
            for user, row in interactions.items()
        }
        filtered = {user: row for user, row in filtered.items() if len(row) >= k}
        if not bad and len(filtered) == len(interactions):
            break
        interactions = filtered
    times = sorted(time for row in interactions.values() for time in row.values())
    test_count = int(len(times) * ratio)
    if test_count < 1:
        raise ValueError("Not enough retained interactions for this split")
    test_time, validation_time = times[-test_count], times[-math.ceil(multiplier * test_count)]
    users, partitions = [], []
    for user, row in interactions.items():
        splits: list[list[str]] = [[], [], []]
        for item, time in sorted(row.items(), key=lambda pair: pair[1]):
            splits[0 if time < validation_time else 1 if time < test_time else 2].append(item)
        if len(splits[0]) >= settings["min_train_length"]:
            users.append(user)
            partitions.append(splits)
    item_ids = sorted({item for splits in partitions for row in splits for item in row})
    random.Random(settings["item_shuffle_seed"]).shuffle(item_ids)
    mapping = {item: index + 1 for index, item in enumerate(item_ids)}
    data = {
        "format": "sidrec_sid_repro_splits_v1",
        "origin": "sid_repro_amazon23_global_time",
        "item_ids": item_ids,
        "user_ids": users,
        "thresholds": {"validation": validation_time, "test": test_time},
        **{
            name: [[mapping[item] for item in splits[index]] for splits in partitions]
            for index, name in enumerate(("train", "validation", "test"))
        },
    }
    validate_splits(data)
    return data


def validate_splits(data: dict) -> None:
    """Reject ambiguous mappings and invalid histories before building a model."""
    if data.get("format") != "sidrec_sid_repro_splits_v1":
        raise ValueError("Expected prepared SID-Repro splits")
    for key in ("item_ids", "user_ids"):
        values = data[key]
        if not values or any(not isinstance(value, str) for value in values):
            raise ValueError(f"{key} must contain nonempty string IDs")
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate {key}")
    count = len(data["item_ids"])
    for name in ("train", "validation", "test"):
        rows = data[name]
        if len(rows) != len(data["user_ids"]):
            raise ValueError("User order must be shared by all splits")
        if not any(rows) or any(
            type(item) is not int or not 1 <= item <= count for row in rows for item in row
        ):
            raise ValueError(f"Invalid or empty {name} split")
        if any(len(row) != len(set(row)) for row in rows):
            raise ValueError("This native profile requires distinct user/item events")
    if any(len(row) < 2 for row in data["train"]):
        raise ValueError("Native training requires at least two items per retained user")
    for train, validation, test in zip(data["train"], data["validation"], data["test"]):
        if set(train) & set(validation) or set(train + validation) & set(test):
            raise ValueError("Native user/item events must not overlap across splits")


def evaluation_rows(data: dict, split: str) -> tuple[list[list[int]], list[list[int]]]:
    """One ranking per eligible user; test history includes validation events."""
    if split not in ("validation", "test"):
        raise ValueError("Expected validation or test")
    histories, targets = [], []
    for train, validation, labels in zip(data["train"], data["validation"], data[split]):
        if labels:
            histories.append(train + (validation if split == "test" else []))
            targets.append(labels)
    return histories, targets


def statistics(data: dict) -> dict:
    """Counts of catalog entries, users and split events for the preparation manifest."""
    return {
        "items": len(data["item_ids"]),
        "users": len(data["user_ids"]),
        **{name: sum(map(len, data[name])) for name in ("train", "validation", "test")},
    }
