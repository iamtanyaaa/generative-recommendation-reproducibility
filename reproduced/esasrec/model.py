"""eSASRec: author LiGR layers composed with the RecTools 0.13 SASRec backbone.

Adapted from blondered/transformer_benchmark and MTS RecTools (Apache-2.0).
Copyright 2025 MTS (Mobile Telesystems). See ../../LICENSES.md and README.md.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SwiGLU(nn.Module):
    def __init__(self, dim: int, multiplier: int, dropout: float):
        super().__init__()
        self.ff_linear_1 = nn.Linear(dim, dim * multiplier, bias=False)
        self.ff_dropout_1 = nn.Dropout(dropout)
        self.ff_linear_2 = nn.Linear(dim * multiplier, dim, bias=False)
        self.ff_linear_3 = nn.Linear(dim, dim * multiplier, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff_linear_2(
            self.ff_dropout_1(F.silu(self.ff_linear_1(x)) * self.ff_linear_3(x))
        )


class LiGRLayer(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, multiplier: int):
        super().__init__()
        self.multi_head_attn = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.layer_norm_1 = nn.LayerNorm(dim)
        self.dropout_1 = nn.Dropout(dropout)
        self.layer_norm_2 = nn.LayerNorm(dim)
        self.feed_forward = SwiGLU(dim, multiplier, dropout)
        self.dropout_2 = nn.Dropout(dropout)
        self.gating_linear_1 = nn.Linear(dim, dim)
        self.gating_linear_2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        query = self.layer_norm_1(x)
        attention = self.multi_head_attn(query, query, query, attn_mask=mask, need_weights=False)[0]
        x = x + self.gating_linear_1(x).sigmoid() * self.dropout_1(attention)
        return x + self.gating_linear_2(x).sigmoid() * self.dropout_2(
            self.feed_forward(self.layer_norm_2(x))
        )


class ESASRec(nn.Module):
    def __init__(self, items: int, settings: dict):
        super().__init__()
        dim, dropout = settings["dim"], settings["dropout"]
        self.heads = settings["heads"]
        self.item_embedding = nn.Embedding(items + 1, dim, padding_idx=0)
        self.item_dropout = nn.Dropout(dropout)
        self.position_embedding = nn.Embedding(settings["max_history"], dim)
        self.embedding_dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            LiGRLayer(dim, self.heads, dropout, settings["ff_multiplier"])
            for _ in range(settings["layers"])
        )

    def initialize_training_weights(self) -> None:
        """RecTools Xavier runs on the training device after creating the first iterator."""
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_normal_(parameter)

    def encode(self, ids: torch.Tensor, item_embeddings: torch.Tensor) -> torch.Tensor:
        length = ids.shape[1]
        positions = torch.tile(torch.arange(length - 1, -1, -1, device=ids.device), (len(ids), 1))
        x = item_embeddings[ids]
        x += self.position_embedding(positions)
        x = self.embedding_dropout(x)
        mask = torch.ones(length, length, dtype=torch.bool, device=ids.device).triu(1)
        mask = torch.zeros_like(mask, dtype=x.dtype).masked_fill_(mask, -torch.inf)[None]
        padding = torch.zeros_like(ids, dtype=x.dtype).masked_fill_(ids.eq(0), -torch.inf)
        mask = mask + padding[:, None, :]
        # RecTools unblocks each diagonal to avoid fully masked PAD queries / NaN gradients.
        mask.diagonal(dim1=1, dim2=2).zero_()
        mask = mask[:, None].expand(-1, self.heads, -1, -1).reshape(-1, length, length)
        for layer in self.layers:
            x = layer(x, mask)
        return x

    def forward(self, ids: torch.Tensor, candidates: torch.Tensor | None = None) -> torch.Tensor:
        items = self.item_dropout(
            self.item_embedding(torch.arange(len(self.item_embedding.weight), device=ids.device))
        )
        sessions = self.encode(ids, items)
        if candidates is None:
            return sessions @ items.T
        return (items[candidates] @ sessions.unsqueeze(-1)).squeeze(-1)

    def catalog_scores(self, ids: torch.Tensor) -> torch.Tensor:
        """The author callback ranks only the last encoded position."""
        items = self.item_dropout(
            self.item_embedding(torch.arange(len(self.item_embedding.weight), device=ids.device))
        )
        return self.encode(ids, items)[:, -1] @ items.T


def sampled_softmax(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Exact RecTools column swap, padded CE, and positive-loss normalization.

    The source excludes zero CE after FP32 saturation as well as PAD. Averaging
    over all non-PAD labels is not equivalent when an active loss rounds to zero.
    """
    if not targets.ne(0).any():
        raise ValueError("No active next-item targets")
    logits = logits.clone()
    logits[:, :, [0, 1]] = logits[:, :, [1, 0]]
    loss = F.cross_entropy(
        logits.transpose(1, 2), targets.ne(0).long(), ignore_index=0, reduction="none"
    )
    loss = loss * targets.ne(0).to(loss.dtype)
    return loss.sum() / loss.gt(0).to(loss.dtype).sum()
