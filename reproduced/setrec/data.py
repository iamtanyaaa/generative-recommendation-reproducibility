"""SETRec item histories and query masks."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset


def history_batch(
    histories: list[list[int]],
    max_length: int | None,
    n_query: int,
    device: str = "cpu",
    *,
    minimum_length: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad 1-based item IDs; repeat the validity mask over each item's queries."""
    if (
        not histories
        or (max_length is not None and max_length < 1)
        or minimum_length < 1
        or n_query < 1
        or any(any(item < 1 for item in row) for row in histories)
    ):
        raise ValueError("A nonempty batch, positive item IDs and positive lengths are required")
    rows = [row[-max_length:] if max_length is not None else row for row in histories]
    length = max(minimum_length, max(map(len, rows)))
    ids = torch.tensor([[0] * (length - len(row)) + row for row in rows], device=device)
    return ids, (ids != 0).repeat_interleave(n_query, dim=1).long()


class TrainingExamples(Dataset):
    """Every prefix of the final training window, including its empty prefix."""

    def __init__(self, sequences: list[list[int]], max_history: int):
        self.sequences = [row[-max_history:] for row in sequences if len(row) >= 2]
        self.indices = [
            (user, end) for user, row in enumerate(self.sequences) for end in range(len(row))
        ]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[list[int], int]:
        user, end = self.indices[index]
        row = self.sequences[user]
        return row[:end], row[end] - 1


def collate(batch: list[tuple[list[int], int]], n_query: int) -> tuple[torch.Tensor, ...]:
    """Keep native left padding and 0-based training labels; do not truncate validation."""
    histories, labels = zip(*batch)
    ids, mask = history_batch(list(histories), None, n_query)
    return ids, mask, torch.tensor(labels)
