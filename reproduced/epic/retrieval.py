"""Exact item support and collision-aware SID resolution for EPIC."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class CandidateSupport:
    """Catalog row indices [A,M], validity [A,M], and exact feasible counts [A]."""

    indices: Tensor
    valid: Tensor
    counts: Tensor


def masked_softmax(scores: Tensor, valid: Tensor) -> Tensor:
    """Normalize nonempty rows; an empty support has exactly zero probability."""
    masked = scores.masked_fill(~valid, -torch.inf)
    masked = torch.where(valid.any(-1, keepdim=True), masked, torch.zeros_like(masked))
    return masked.softmax(-1).masked_fill(~valid, 0.0)


class ItemCatalog(nn.Module):
    """Fixed global SID tokens [N, H]; row r corresponds to item ID r+1.

    Resolution retains duplicate item rows so ambiguous tuples receive no credit.
    The adapter separately constructs a catalog of unique tuples for reasoning.
    Buffers come from the SID artifact and are not stored in checkpoints.
    """

    def __init__(self, tokens: Tensor, codebook_size: int):
        super().__init__()
        if tokens.ndim != 2 or tokens.shape[0] == 0 or tokens.shape[1] < 2:
            raise ValueError("Expected a nonempty [items, positions] SID table")
        if tokens.dtype != torch.long or codebook_size < 2:
            raise ValueError("SID tokens must be int64, with codebook_size >= 2")
        offsets = torch.arange(tokens.shape[1], device=tokens.device) * codebook_size + 1
        codes = tokens - offsets
        if ((codes < 0) | (codes >= codebook_size)).any():
            raise ValueError("SID tokens must use LLaDA's position offsets (PAD=0)")
        self.register_buffer("tokens", tokens.detach().clone(), persistent=False)

    @torch.no_grad()
    def resolve(self, sids: Tensor) -> tuple[Tensor, Tensor]:
        """Resolve [...,H] to IDs [...], using -1 for invalid/ambiguous tuples.

        The second tensor contains preimage sizes, distinguishing invalid (0)
        from ambiguous (>1). Ranked slots are never compacted.
        """
        shape = sids.shape[:-1]
        flat = sids.reshape(-1, self.tokens.shape[1])
        matches = torch.ones((len(flat), len(self.tokens)), dtype=torch.bool, device=sids.device)
        for head in range(flat.shape[1]):
            matches &= flat[:, head, None].eq(self.tokens[None, :, head])
        counts = matches.sum(-1)
        item_ids = matches.long().argmax(-1) + 1
        item_ids = item_ids.masked_fill(counts.ne(1), -1)
        return item_ids.reshape(shape), counts.reshape(shape)
