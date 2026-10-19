"""Compact train-only catalog and indexed temporal training windows."""

from __future__ import annotations

from array import array
from bisect import bisect_right
from heapq import merge
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import read_events, split_path


class TrainingData(Dataset):
    """Store each interaction once, rather than materializing every prefix.

    Dense windows overlap by one event so every train transition is supervised
    exactly once. Prefix windows supervise only their last next-item target.
    Canonical dataset IDs remain unchanged outside the model's compact vocabulary.
    """

    def __init__(
        self,
        root: Path,
        history: int,
        *,
        dense: bool,
        all_tokens: bool = False,
        include_first: bool = False,
        fit_splits: tuple[str, ...] = ("train",),
    ):
        if history < 1:
            raise ValueError("History must be positive")
        if fit_splits not in {("train",), ("train", "validation")}:
            raise ValueError("Fitting may use train or train+validation, never test")
        self.fit_splits = fit_splits
        self.history, self.dense = history, dense
        self.all_tokens = all_tokens
        self.include_first = include_first
        if include_first and (dense or all_tokens):
            raise ValueError("Initial-item examples require prefix windows")
        values, offsets = array("q"), [0]
        streams = [read_events(split_path(root, split)) for split in fit_splits]
        events = merge(*streams, key=lambda row: (row.uid, row.timestamp))
        for _, events in groupby(events, key=lambda x: x.uid):
            values.extend(event.item_id for event in events)
            offsets.append(len(values))
        original = np.asarray(values, dtype=np.int64)
        if not len(original):
            raise ValueError("Empty training data")
        self.catalog = np.unique(original)
        self.items = (np.searchsorted(self.catalog, original) + 1).astype(np.int32)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        transitions = np.maximum(np.diff(self.offsets) - 1, 0)
        counts = (transitions + history - 1) // history if dense else transitions
        if include_first:
            counts = np.diff(self.offsets)
        if all_tokens:
            counts = (np.diff(self.offsets) + history) // (history + 1)
        self.ends = np.cumsum(counts)
        self.transitions = int(transitions.sum())
        if not len(self):
            raise ValueError("Training needs at least one next-item transition")

    def __len__(self) -> int:
        return int(self.ends[-1])

    def __getitem__(self, index: int) -> torch.Tensor:
        if not 0 <= index < len(self):
            raise IndexError(index)
        user = bisect_right(self.ends, index)
        local = index - (int(self.ends[user - 1]) if user else 0)
        start, end = map(int, self.offsets[user : user + 2])
        if self.all_tokens:
            start += local * (self.history + 1)
            end = min(end, start + self.history + 1)
        elif self.dense:
            start += local * self.history
            end = min(end, start + self.history + 1)
        else:
            end = start + local + (1 if self.include_first else 2)
            start = max(start, end - self.history - 1)
        row = torch.zeros(self.history + 1, dtype=torch.long)
        row[-(end - start) :] = torch.from_numpy(self.items[start:end].astype(np.int64))
        return row

    def histories(self, rows: list[tuple[int, ...]], device: str) -> torch.Tensor:
        """Cold history items occupy masked PAD slots; their positions are preserved."""
        result = np.zeros((len(rows), self.history), dtype=np.int64)
        for index, history in enumerate(rows):
            history = np.asarray(history[-self.history :], dtype=np.int64)
            if not len(history):
                continue
            positions = np.searchsorted(self.catalog, history)
            safe = np.minimum(positions, len(self.catalog) - 1)
            known = (positions < len(self.catalog)) & (self.catalog[safe] == history)
            result[index, -len(history) :] = np.where(known, positions + 1, 0)
        return torch.as_tensor(result, device=device)


def right_pad(
    histories: torch.Tensor, lengths: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Move a left-padded span to the right-padded native layout.

    Evaluation supplies raw history lengths: unknown catalog items are masked
    slots inside that span, including at its boundaries, never removed events.
    """
    width = histories.shape[1]
    if lengths is None:
        positions = torch.arange(width, device=histories.device)[None, :]
        first = positions.expand_as(histories).masked_fill(histories.eq(0), width).amin(1)
        lengths = width - first
    if bool(((lengths < 0) | (lengths > width)).any()):
        raise ValueError("History span exceeds its tensor width")
    positions = torch.arange(width, device=histories.device)[None, :]
    indices = (positions + width - lengths[:, None]).clamp(max=width - 1)
    packed = histories.gather(1, indices).masked_fill(positions >= lengths[:, None], 0)
    return packed, lengths


class RPGTrainingData(TrainingData):
    """Released RPG windows: one dense initial window, then sliding last targets."""

    native_rpg = True

    def __init__(self, root: Path, history: int, *, fit_splits=("train",)):
        super().__init__(root, history, dense=False, fit_splits=fit_splits)
        lengths = np.diff(self.offsets)
        self.ends = np.cumsum(np.where(lengths > 1, np.maximum(lengths - history, 1), 0))

    def __getitem__(self, index: int) -> torch.Tensor:
        if not 0 <= index < len(self):
            raise IndexError(index)
        user = bisect_right(self.ends, index)
        local = index - (int(self.ends[user - 1]) if user else 0)
        start, stop = map(int, self.offsets[user : user + 2])
        start += local
        stop = min(stop, start + self.history + 1)
        length = stop - start - 1
        rows = torch.zeros((2, self.history), dtype=torch.long)
        rows[1].fill_(-100)
        rows[0, :length] = torch.from_numpy(self.items[start : stop - 1].astype(np.int64))
        if local == 0:
            rows[1, :length] = torch.from_numpy(self.items[start + 1 : stop].astype(np.int64))
        else:
            rows[1, length - 1] = int(self.items[stop - 1])
        return rows
