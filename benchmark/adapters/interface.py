"""Structural training boundary; implementations need no common superclass."""

from dataclasses import dataclass
from typing import Protocol

import torch

from ..training_data import TrainingData


@dataclass(frozen=True)
class BatchResult:
    """Loss numerator and native denominator for reporting, after backward."""

    loss_sum: float
    weight: int


class ModelAdapter(Protocol):
    model: torch.nn.Module
    data: TrainingData
    device: str
    profile: dict
    full_batch_objective: bool

    def configure_optimizer(self) -> torch.optim.Optimizer: ...

    def backward_batch(
        self, rows: torch.Tensor, micro: int, update: int, total: int
    ) -> BatchResult | None:
        """Leave normalized gradients; None consumes a batch without an optimizer step."""
        ...

    def prepare_evaluation(self) -> None: ...

    def recommend(self, histories: list[list[int]], k: int) -> list[list[int]]:
        """Rank canonical item IDs, preserving raw history lengths and invalid slots."""
        ...
