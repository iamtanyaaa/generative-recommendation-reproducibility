"""DDP loss and independent infinite training streams for native MaskGR batches."""

from __future__ import annotations

import random

import torch
from torch.utils.data import IterableDataset, get_worker_info

from .data import SequenceDataset
from .model import DiscreteDiffusionModule


class TrainingStream(IterableDataset):
    """All ranks/workers read all examples, with independent bounded row shuffles.

    The release assigns every training file to every worker and shuffles rows
    with a buffer of 128. JSONL conversion removes TFRecord partition boundaries;
    this retains the stream topology and buffer width, not exact TensorFlow RNG.
    Epoch exhaustion is invisible to the optimizer, as in the unbounded source.
    """

    def __init__(
        self,
        dataset: SequenceDataset,
        rank: int,
        buffer_size: int = 128,
        shard_lengths: list[int] | None = None,
    ):
        self.dataset = dataset
        self.rank = rank
        self.buffer_size = buffer_size
        if buffer_size < 1:
            raise ValueError("Shuffle buffer must be positive")
        lengths = shard_lengths if shard_lengths is not None else [len(dataset)]
        if not lengths or any(n <= 0 for n in lengths) or sum(lengths) != len(dataset):
            raise ValueError("Training shard lengths must cover the original JSONL rows exactly")
        self.shards = []
        start = 0
        for length in lengths:
            self.shards.append(range(start, start + length))
            start += length

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        rng = random.Random(self.rank * workers + worker)
        shards = self.shards.copy()
        while True:
            # Native TFRecordIterator.shuffle resets the file-shuffle seed each pass
            # and mutates the prior file order. Keep that behavior separate from rows.
            random.Random(self.rank * workers + worker).shuffle(shards)
            rows = (row for shard in shards for row in shard)
            buffer = [next(rows) for _ in range(min(self.buffer_size, len(self.dataset)))]
            for row in rows:
                index = rng.randrange(len(buffer))
                yield self.dataset[buffer[index]]
                buffer[index] = row
            while buffer:
                yield self.dataset[buffer.pop(rng.randrange(len(buffer)))]


class TrainingObjective(torch.nn.Module):
    """Put corruption, native forward and loss inside DDP's forward boundary."""

    def __init__(self, model: DiscreteDiffusionModule):
        super().__init__()
        self.model = model

    def forward(self, inputs, labels):
        inputs, labels, fractions = self.model.mask_input_and_labels(inputs, labels)
        if not labels.labels["sequence_data"].numel():
            # All ranks must enter backward, including a rank without masked labels.
            # Every trainable parameter participates in a zero loss on that rank.
            return sum(parameter.sum() * 0 for parameter in self.model.parameters()), False
        _, loss = self.model.model_step(inputs, labels, fractions)
        return loss, True
