"""Gradient accumulation for additive native objectives."""

from collections.abc import Callable

import torch

from .interface import BatchResult


def backward_objective(
    model: torch.nn.Module,
    objective: Callable[[torch.Tensor, int, int], tuple[torch.Tensor, int]],
    rows: torch.Tensor,
    micro: int,
    update: int,
    total: int,
    device: str,
    *,
    shared_graph: bool = False,
) -> BatchResult:
    """Accumulate sums, then divide once by the native loss denominator."""
    numerator, denominator = 0.0, 0
    chunks = rows.split(micro)
    for index, chunk in enumerate(chunks):
        loss_sum, count = objective(chunk.to(device), update, total)
        if not torch.isfinite(loss_sum):
            raise FloatingPointError(f"Nonfinite training loss at update {update}")
        loss_sum.backward(retain_graph=shared_graph and index + 1 < len(chunks))
        numerator += float(loss_sum.detach())
        denominator += count
    if not denominator:
        raise FloatingPointError("Native loss denominator is zero")
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(denominator)
    return BatchResult(numerator, denominator)
