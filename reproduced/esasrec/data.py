"""S3Rec preprocessed sequences and the author's Beauty leave-one-out protocol."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset


def prepare(path: Path, max_history: int) -> dict:
    sequences = []
    users = set()
    for line in path.read_text().splitlines():
        user, *items = line.split()
        if user in users or len(items) < 4 or any(int(item) < 1 for item in items):
            raise ValueError("Expected unique S3Rec users and >=4 positive item IDs")
        users.add(user)
        sequences.append((user, items))
    if not sequences:
        raise ValueError("Empty dataset")
    # RecTools stable global timestamp sort, then per-user tail(max_history + 1).
    train_rows = sorted(
        (position, row, item)
        for row, (_, items) in enumerate(sequences)
        for position, item in enumerate(items[:-2])
        if position >= len(items[:-2]) - max_history - 1
    )
    user_order = list(dict.fromkeys(row for _, row, _ in train_rows))
    item_ids = list(dict.fromkeys(item for _, _, item in train_rows))
    mapping = {item: index + 1 for index, item in enumerate(item_ids)}
    outer_catalog = {item for _, items in sequences for item in items[:-1]}
    train, validation, test = [], [], []
    counts = {"users": len(sequences), "test_cold": 0, "test_seen": 0, "validation_cold": 0}
    for user, items in sequences:
        train_items = items[:-2][-max_history - 1 :]
        ids = [mapping[item] for item in train_items]
        train.append(ids)
        if items[-2] in mapping:
            validation.append({"user": user, "history": ids, "target": mapping[items[-2]]})
        else:
            counts["validation_cold"] += 1
        if items[-1] not in outer_catalog:
            counts["test_cold"] += 1
        elif items[-1] in items[:-1]:
            counts["test_seen"] += 1
        else:
            # Model recommendation filters unknown model items before truncating history.
            history = [mapping[item] for item in items[:-1] if item in mapping]
            test.append({"user": user, "history": history, "target": mapping.get(items[-1], -1)})
    order = {sequences[row][0]: index for index, row in enumerate(user_order)}
    validation.sort(key=lambda row: order[row["user"]])
    return {
        "format": "esasrec_s3rec_loo_v1",
        "max_history": max_history,
        "item_ids": item_ids,
        "train": [train[row] for row in user_order],
        "validation": validation,
        "test": test,
        "stats": {
            **counts,
            "items": len(item_ids),
            "validation": len(validation),
            "test": len(test),
            "test_model_unknown": sum(row["target"] == -1 for row in test),
        },
    }


def histories(rows: list[list[int]], length: int) -> torch.Tensor:
    ids = torch.zeros(len(rows), length, dtype=torch.long)
    for index, row in enumerate(rows):
        tail = row[-length:]
        if tail:
            ids[index, -len(tail) :] = torch.tensor(tail)
    return ids


class TrainingExamples(Dataset):
    def __init__(self, rows: list[list[int]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> list[int]:
        return self.rows[index]


def collate(rows: list[list[int]], *, length: int, items: int, negatives: int) -> dict:
    x = histories([row[:-1] for row in rows], length)
    y = histories([row[1:] for row in rows], length)
    return {"x": x, "y": y, "negatives": torch.randint(1, items + 1, (*x.shape, negatives))}


def collate_validation(rows: list[dict], *, length: int, items: int, negatives: int) -> dict:
    """Native validation samples negatives for its loss before catalog RecallCallback."""
    return {
        "x": histories([row["history"] for row in rows], length),
        "y": torch.tensor([[row["target"]] for row in rows]),
        "negatives": torch.randint(1, items + 1, (len(rows), 1, negatives)),
    }
