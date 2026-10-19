"""Streaming views of existing prepared events; never filter or split raw data again."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from heapq import merge
from itertools import groupby
from pathlib import Path
from typing import Iterable, Iterator


@dataclass(frozen=True)
class Event:
    uid: int
    item_id: int
    timestamp: int


@dataclass(frozen=True)
class Query:
    uid: int
    history: tuple[int, ...]
    targets: tuple[int, ...]
    first_target_tied: bool = False


def split_path(root: Path, split: str) -> Path:
    """Resolve the notebook validation alias without modifying prepared inputs."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("Unknown prepared split")
    path = root / f"{split}.parquet"
    if split == "validation":
        alias = root / "val.parquet"
        if path.exists() and alias.exists():
            from sidrec.data.sources import checksum

            if checksum(path) != checksum(alias):
                raise ValueError("Conflicting validation.parquet and val.parquet")
        elif alias.exists():
            return alias
    return path


def read_events(path: Path) -> Iterator[Event]:
    """Read user/time order, preserving the artifact's integer timestamp unit.

    Temporal views compare timestamps only; keeping native milliseconds avoids
    merging distinct Amazon 2023 events by rounding them to whole seconds.
    """
    import pyarrow.parquet as pq

    previous = None
    for batch in pq.ParquetFile(path).iter_batches(columns=["uid", "item_id", "timestamp"]):
        columns = batch.to_pydict()
        for uid, item, time in zip(columns["uid"], columns["item_id"], columns["timestamp"]):
            if any(not isinstance(v, int) for v in (uid, item, time)) or item < 1:
                raise ValueError("Expected integer events with item IDs starting at 1")
            key = (uid, time)
            if previous is not None and key < previous:
                raise ValueError("Prepared events must be ordered by user and timestamp")
            previous = key
            yield Event(uid, item, time)


def training_examples(
    events: Iterable[Event], max_history: int
) -> Iterator[tuple[int, tuple[int, ...], int]]:
    """Next-item prefixes drawn exclusively from train; keep repeats and tie order."""
    if max_history < 1:
        raise ValueError("max_history must be positive")
    for uid, rows in groupby(events, key=lambda e: e.uid):
        history: deque[int] = deque(maxlen=max_history)
        for event in rows:
            if history:
                yield uid, tuple(history), event.item_id
            history.append(event.item_id)


def evaluation_queries(
    history_events: Iterable[Event], heldout_events: Iterable[Event], max_history: int
) -> Iterator[Query]:
    """One fixed history per window and user, with unique binary-relevance targets.

    The caller chooses train for validation and train+validation for test.
    Target order preserves first occurrence, including the artifact's order for
    equal timestamps. The first target is the first event, not the first warm item.
    Held-out events never enter the history inside their evaluation window.
    Cold users remain explicit as empty-history queries.
    """
    if max_history < 1:
        raise ValueError("max_history must be positive")
    histories = iter(groupby(history_events, key=lambda e: e.uid))
    current = next(histories, None)
    for uid, rows in groupby(heldout_events, key=lambda e: e.uid):
        while current is not None and current[0] < uid:
            current = next(histories, None)
        history: deque[int] = deque(maxlen=max_history)
        last_time = None
        if current is not None and current[0] == uid:
            for event in current[1]:
                history.append(event.item_id)
                last_time = event.timestamp
            current = next(histories, None)
        targets = {}
        first_time = first_item = None
        first_target_tied = False
        for event in rows:
            if last_time is not None and event.timestamp <= last_time:
                raise ValueError("Evaluation history overlaps the held-out time window")
            if first_time is None:
                first_time, first_item = event.timestamp, event.item_id
            elif event.timestamp == first_time and event.item_id != first_item:
                first_target_tied = True
            targets[event.item_id] = None
        targets = tuple(targets)
        yield Query(uid, tuple(history), targets, first_target_tied)


def query_stream(root: Path, split: str, max_history: int) -> Iterator[Query]:
    if split not in {"validation", "test"}:
        raise ValueError("Evaluation split must be validation or test")
    history = read_events(split_path(root, "train"))
    if split == "test":
        history = merge(
            history,
            read_events(split_path(root, "validation")),
            key=lambda e: (e.uid, e.timestamp),
        )
    return evaluation_queries(history, read_events(split_path(root, split)), max_history)
