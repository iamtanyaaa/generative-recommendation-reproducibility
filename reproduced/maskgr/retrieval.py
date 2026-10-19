"""Decode native SID candidates and optionally project to the catalog."""

from __future__ import annotations

import torch

from .model import DiscreteDiffusionModule


@torch.no_grad()
def recommend(
    model: DiscreteDiffusionModule, batch: tuple
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return native (possibly projected) offset SID tokens, beam scores and targets."""
    inputs, labels = batch
    generated, scores = model.beam_search_generation(inputs, labels)
    _, targets = model.transform_input_and_labels(
        inputs.transformed_sequences["sequence_data"],
        labels.labels["sequence_data"],
        labels.label_location["sequence_data"],
    )
    if model.projection:
        generated = model.project_generated_ids(generated)
    return generated, scores, targets.reshape(generated.shape[0], -1)


def project_generated_ids(model, generated_ids: torch.Tensor) -> torch.Tensor:
    """
    For each generated_id, if it exists in transformed_codebooks, keep it as is.
    Otherwise, replace it with the codebook entry with maximum similarity (dot product).
    Args:
        generated_ids: Tensor of shape (bs, num_candidates, num_hierarchies)
    Returns:
        projected_ids: Tensor of same shape as generated_ids
    """
    if model.transformed_codebooks is None:
        model.transformed_codebooks, _ = model.transform_input_and_labels(
            model.codebooks.to(model.device), None, None
        )
    bs, num_candidates, num_hierarchies = generated_ids.shape
    codebooks = model.transformed_codebooks

    flat_gen = generated_ids.view(-1, num_hierarchies)
    codebooks_exp = codebooks.unsqueeze(0)
    flat_gen_exp = flat_gen.unsqueeze(1)

    matches = (flat_gen_exp == codebooks_exp).sum(dim=2)
    match_idx = matches.float().argmax(dim=1)
    projected_ids_flat = codebooks[match_idx]
    return projected_ids_flat.reshape(bs, num_candidates, num_hierarchies)
