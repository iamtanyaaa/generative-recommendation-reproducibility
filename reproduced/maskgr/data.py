"""Translate prepared item sequences and SID artifacts to native MaskGR batches."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import torch
from torch.utils.data import Dataset


def sequence_sha256(path: Path) -> str:
    """Hash original JSONL bytes, allowing lossless gzip delivery."""
    with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_catalog(path: Path, num_positions: int, vocab_size: int) -> tuple[list[str], torch.Tensor]:
    """Load an NPZ containing item_ids [items] and local SID codes [items, positions]."""
    with np.load(path, allow_pickle=False) as artifact:
        ids, codes = artifact["item_ids"], artifact["sids"]
    if ids.ndim != 1 or ids.dtype.kind not in ("U", "S") or len(ids) == 0:
        raise ValueError("item_ids must be a nonempty string array")
    item_ids = ids.astype(str).tolist()
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("Catalog item IDs must be unique; SID collisions are allowed")
    if codes.shape != (len(ids), num_positions) or codes.dtype.kind not in ("i", "u"):
        raise ValueError("sids must be an integer matrix [items, num_positions]")
    if np.any(codes < 0) or np.any(codes >= vocab_size):
        raise ValueError("SID codes must lie in [0, vocab_size)")
    return item_ids, torch.from_numpy(codes.astype(np.int64))


class SequenceDataset(Dataset):
    """Read already split JSONL examples; no re-splitting or prefix expansion."""

    def __init__(self, path: Path, item_ids: list[str], sids: torch.Tensor, max_tokens: int):
        self.sids = sids
        self.sequences: list[list[int]] = []
        item_to_row = {item: row for row, item in enumerate(item_ids)}
        max_items = max_tokens // sids.shape[1]
        with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                example = json.loads(line)
                history = example["history_item_ids"]
                if not isinstance(history, list):
                    raise ValueError(f"{path}:{line_number}: history must be a list")
                sequence = history + [example["target_item_id"]]
                if any(not isinstance(item, str) or item not in item_to_row for item in sequence):
                    raise ValueError(f"{path}:{line_number}: unknown or non-string item ID")
                self.sequences.append([item_to_row[item] for item in sequence[-max_items:]])
        if not self.sequences:
            raise ValueError(f"Empty dataset: {path}")

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.sids[self.sequences[index]].flatten()


def collate(
    sequences: list[torch.Tensor],
    num_positions: int,
    vocab_size: int,
    evaluate: bool = False,
    max_tokens: int | None = None,
) -> tuple[SequentialModelInputData, SequentialModuleLabelData]:
    """Right-pad with -1; evaluation masks exactly the final item's SID tokens."""
    tokens = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=-1)
    if max_tokens is not None:
        if tokens.shape[1] > max_tokens:
            raise ValueError("Sequences must be truncated to max_tokens before collating")
    labels = torch.empty(0, dtype=torch.long)
    locations = torch.empty((0, 2), dtype=torch.long)
    if evaluate:
        if any(len(sequence) < 2 * num_positions for sequence in sequences):
            raise ValueError("Evaluation requires at least one history item and a target")
        starts = torch.tensor([len(sequence) - num_positions for sequence in sequences])
        columns = starts[:, None] + torch.arange(num_positions)[None, :]
        rows = torch.arange(len(sequences))[:, None].expand_as(columns)
        locations = torch.stack((rows.flatten(), columns.flatten()), dim=1)
        labels = tokens[rows, columns].flatten().clone()
        tokens[rows, columns] = vocab_size
    return (
        SequentialModelInputData(transformed_sequences={"sequence_data": tokens}),
        SequentialModuleLabelData(
            labels={"sequence_data": labels}, label_location={"sequence_data": locations}
        ),
    )


def move_batch(batch: tuple, device: torch.device) -> tuple:
    """Move native batch tensors explicitly; item/SID mappings stay on CPU."""
    inputs, labels = batch
    inputs.transformed_sequences = {
        key: value.to(device) for key, value in inputs.transformed_sequences.items()
    }
    labels.labels = {key: value.to(device) for key, value in labels.labels.items()}
    labels.label_location = {key: value.to(device) for key, value in labels.label_location.items()}
    return inputs, labels


@dataclass
class SequentialModuleLabelData:
    """The label data class used to wrap the label data for training/testing.

    Parameters
    ----------
    labels: Dict[str, torch.Tensor]
        Dictionary of label_name to label tensor.
        Label tensor is the shape of mask size # long tensor
    label_location: Dict[str, torch.Tensor]
        Dictionary of label_name to label location tensor.
        Label location tensor is the shape of mask_size, 2 as it contains coordinates # long tensor
    """

    labels: Dict[str, torch.Tensor] = field(default_factory=dict)
    label_location: Dict[str, torch.Tensor] = field(default_factory=dict)
    attention_mask: Dict[str, torch.Tensor] = field(default_factory=dict)


@dataclass
class SequentialModelInputData:
    """The model input data class used to wrap the model input data for training/testing.

    Parameters
    ----------
    user_id_list: Union[torch.Tensor, List[str], None]
        Tensor or list of user_ids.
    transformed_sequences: Dict[str, torch.Tensor]
        Dictionary of sequence_name to sequence tensor.
        Sequence tensor is (batch_size_per_device x sequence length)
    mask: torch.Tensor
        The mask for the sequence data.
        (batch_size_per_device x sequence length)
    """

    user_id_list: Union[torch.Tensor, List[str], None] = None
    transformed_sequences: Dict[str, torch.Tensor] = field(default_factory=dict)
    mask: torch.Tensor = None  # Single mask if needed as all sequences are padded the same way.
