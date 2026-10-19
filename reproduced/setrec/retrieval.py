"""Catalog scoring with SETRec CF/semantic query weights."""

from __future__ import annotations

import torch

from .model import T54Rec


@torch.no_grad()
def prepare_catalog(model: T54Rec) -> None:
    """Refresh once per evaluation/checkpoint; call only with frozen eval-mode weights."""
    if model.training:
        raise ValueError("Catalog caching requires eval mode")
    model.recon_all = model.tokenize_all()
    ids = torch.arange(1, model.m_item + 1, device=next(model.parameters()).device)
    model.all_cf = model.input_proj(model.input_embeds[0](ids)).unsqueeze(0)


@torch.no_grad()
def cached_scores(
    model: T54Rec, histories: torch.Tensor, mask: torch.Tensor, beta: float
) -> torch.Tensor:
    """Score with projections prepared after the last model update."""
    if model.training or not 0 <= beta <= 1:
        raise ValueError("Cached scoring requires eval mode and beta in [0, 1]")
    model.beta = torch.tensor([1 - beta] + [beta] * model.n_sem, device=histories.device)
    return model.predict(histories, mask, inference=True)[1].reshape(len(histories), model.m_item)


@torch.no_grad()
def catalog_scores(
    model: T54Rec, histories: torch.Tensor, mask: torch.Tensor, beta: float
) -> torch.Tensor:
    """Return [batch, items] native scores; beta must be selected on validation data."""
    if not 0 <= beta <= 1:
        raise ValueError("beta must lie in [0, 1]")
    was_training = model.training
    model.eval()
    try:
        # Refresh after training/checkpoint loading; do not reuse stale feature projections.
        prepare_catalog(model)
        return cached_scores(model, histories, mask, beta)
    finally:
        model.train(was_training)
